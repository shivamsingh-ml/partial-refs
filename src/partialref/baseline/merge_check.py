"""Does the merged, served baseline answer like the model that was trained? (step 3c, 2026-12-11)

merge_vision_lora.py proves the merge arithmetic and says itself that it does not prove serving: "diff ~20 tooth
calls against the same cases run with the adapter applied at load time". This does that, on rows of the training
run's own eval cases (held out of training, development cases only):

  hf       the trained model as training saw it: bf16 Qwen3.5-9B + the LoRA adapter (peft), prompt and images built
           by the training collator's own path (sft_prompt.build_row_messages / render_chat_text, PIL images),
           greedy, no schema constraint (transformers has none); and the same with the adapter switched off
           (hf_base, the control: which answers does the adapter change?).
  vllm     the deployed model: the merged AWQ checkpoint behind the submitted vLLM server (competition_runner.py
           --serve-only), the same messages sent with the submitted call_vllm_messages (schema-constrained, as in
           the pipeline), TEMPERATURE=0 so the draw is replayable.
  compare  per supervised field (mask value None, as in the collator's loss; visual_evidence left out): hf vs
           vllm agreement, and each against the training target; the same on the fields the adapter changes; and
           served vs training prompt length in tokens (POST /tokenize).

Expected differences, not errors: AWQ quantises the MLP weights the adapter never touched (bf16 there in hf), and
only vllm decodes under the schema. So agreement is not 100% by design; the number to read is whether vllm's
agreement with the target is close to hf's. Prints counts only, never report text.

    python -m partialref.baseline.merge_check select --rows R --cases F016,P005,S0000 --per-case 8 --out D
    python -m partialref.baseline.merge_check hf --sel D/rows.jsonl --model M --adapter A --root Q --out D/hf.jsonl
    python -m partialref.baseline.merge_check vllm --sel D/rows.jsonl --port P --root Q --out D/vllm.jsonl
    python -m partialref.baseline.merge_check compare --dir D
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parents[3] / "external/odin2026/vqa/code"
EVIDENCE = "visual_evidence"
MISSING = "<missing>"


def _key(r: dict) -> str:
    return f"{r['case_id']}|{r.get('fdi', '')}|{r.get('call_key', '')}"


def select(rows: Path, cases: list[str], per_case: int, out: Path) -> list[dict]:
    """Per case: the first `per_case` tooth rows and the first 2 arch rows, in file order (deterministic)."""
    picked: dict[str, list] = {c: [] for c in cases}
    n_arch = {c: 0 for c in cases}
    for line in rows.open():
        r = json.loads(line)
        c = r["case_id"]
        if c not in picked:
            continue
        if r.get("kind") == "arch":
            if n_arch[c] < 2:
                picked[c].append(r)
                n_arch[c] += 1
        elif sum(1 for x in picked[c] if x.get("kind") != "arch") < per_case:
            picked[c].append(r)
    sel = [r for c in cases for r in picked[c]]
    missing = [c for c in cases if not picked[c]]
    if missing:
        raise SystemExit(f"no rows for {missing}")
    out.mkdir(parents=True, exist_ok=True)
    with (out / "rows.jsonl").open("w") as f:
        for r in sel:
            f.write(json.dumps(r) + "\n")
    print(json.dumps({"rows": len(sel), "by_case": {c: len(v) for c, v in picked.items()},
                      "arch": sum(n_arch.values())}))
    return sel


def _load_sel(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.open()]


def run_hf(sel: Path, model: Path, adapter: Path, root: Path, out: Path, max_new: int) -> None:
    """Writes `out` (base + adapter) and `<out stem>_base.jsonl` (the same base model with the adapter switched off:
    the control that shows which answers the adapter changes)."""
    sys.path.insert(0, str(CODE))
    import torch
    from peft import PeftModel
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor

    import sft_prompt as SP

    proc = AutoProcessor.from_pretrained(str(model))
    tok = proc.tokenizer
    # the bf16 checkpoint has no generation_config.json and stops only at <|endoftext|>; the server stops at
    # <|im_end|> as well (the merged checkpoint's generation_config), so both are stop tokens here
    stop = [tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")]
    m = AutoModelForImageTextToText.from_pretrained(str(model), dtype=torch.bfloat16, device_map={"": 0},
                                                    low_cpu_mem_usage=True)
    m = PeftModel.from_pretrained(m, str(adapter)).eval()
    n_lora = sum(1 for name, _ in m.named_modules() if name.endswith("lora_A"))
    print(f"hf: {n_lora} LoRA module(s) loaded", flush=True)
    base_out = out.with_name(out.stem + "_base.jsonl")
    with out.open("w") as f, base_out.open("w") as fb:
        for r in _load_sel(sel):
            messages, _ = SP.build_row_messages(r, root)
            text = SP.render_chat_text(proc, messages)
            images = [Image.open(p).convert("RGB") for p in SP.image_paths(r, root)]
            enc = proc(text=[text], images=images, return_tensors="pt").to(m.device)
            n_prompt = int(enc["input_ids"].shape[1])
            for handle, adapter_on in ((f, True), (fb, False)):
                with torch.no_grad():
                    if adapter_on:
                        gen = m.generate(**enc, max_new_tokens=max_new, do_sample=False, eos_token_id=stop,
                                         pad_token_id=stop[1])
                    else:
                        with m.disable_adapter():
                            gen = m.generate(**enc, max_new_tokens=max_new, do_sample=False, eos_token_id=stop,
                                             pad_token_id=stop[1])
                n_new = int(gen.shape[1] - n_prompt)
                raw = tok.decode(gen[0, n_prompt:], skip_special_tokens=True)
                handle.write(json.dumps({"key": _key(r), "raw": raw, "n_prompt": n_prompt, "n_new": n_new,
                                         "hit_max": n_new >= max_new}) + "\n")
                handle.flush()
                print(f"hf{'' if adapter_on else '_base'} {_key(r)} prompt={n_prompt} new={n_new}", flush=True)


def _served_prompt_tokens(port: int, messages: list) -> int | None:
    """Prompt length as the server builds it (POST /tokenize, same chat_template_kwargs as the pipeline): compared
    with hf's n_prompt, it shows whether served and training prompts are the same length (content format)."""
    import urllib.request

    body = json.dumps({"model": "qwen3.5-vl", "messages": messages, "add_generation_prompt": True,
                       "chat_template_kwargs": {"enable_thinking": False}}).encode()
    try:
        req = urllib.request.Request(f"http://127.0.0.1:{port}/tokenize", body, {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as resp:
            return int(json.loads(resp.read())["count"])
    except Exception as e:                                                   # noqa: BLE001
        print(f"tokenize failed: {type(e).__name__}: {e}", flush=True)
        return None


def run_vllm(sel: Path, port: int, root: Path, out: Path, max_new: int) -> None:
    import os

    os.environ["TEMPERATURE"] = "0"           # read at import of run_vqa_inference
    sys.path.insert(0, str(CODE))
    from openai import OpenAI

    import run_vqa_inference as RVI
    import sft_prompt as SP

    assert RVI.TEMPERATURE == "0" and RVI.STRUCTURED_OUTPUTS
    client = OpenAI(base_url=f"http://127.0.0.1:{port}/v1", api_key="EMPTY")
    with out.open("w") as f:
        for r in _load_sel(sel):
            messages, schema = SP.build_row_messages(r, root)
            # the pipeline gives arch calls 8192 tokens and tooth calls 4096 (run_vqa_inference)
            mt = 8192 if r.get("kind") == "arch" else max_new
            # retries=1: a retry would draw at RETRY_TEMPERATURE, i.e. no longer greedy; a failure stays a failure
            try:
                raw = RVI.call_vllm_messages(client, "qwen3.5-vl", messages, max_tokens=mt, json_schema=schema,
                                             retries=1)
            except Exception as e:                                           # noqa: BLE001
                print(f"vllm {_key(r)} FAILED {type(e).__name__}: {e}", flush=True)
                raw = None
            n_served = _served_prompt_tokens(port, messages)
            f.write(json.dumps({"key": _key(r), "raw": raw, "n_prompt_served": n_served}) + "\n")
            f.flush()
            print(f"vllm {_key(r)} prompt={n_served} out_chars={len(raw or '')}", flush=True)


def _parse(raw: str | None) -> dict | None:
    if not raw:
        return None
    s = raw.strip()
    if s.startswith("```"):
        s = s.strip("`").removeprefix("json").strip()
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        return None


def compare(d: Path) -> dict:
    """hf vs vllm vs target per supervised field; the same on the fields where the adapter changes the answer
    (hf != hf_base): agreement there is the direct evidence that the merged model carries the adapter."""
    rows = {_key(r): r for r in _load_sel(d / "rows.jsonl")}
    raw = {name: {o["key"]: o for o in map(json.loads, (d / f"{name}.jsonl").open())}
           for name in ("hf", "hf_base", "vllm")}
    outs = {name: {k: _parse(o["raw"]) for k, o in v.items()} for name, v in raw.items()}
    keys = ("fields", "hf_eq_vllm", "hf_eq_target", "vllm_eq_target", "base_eq_target")
    n = dict.fromkeys(keys + ("hf_missing", "vllm_missing", "base_missing"), 0)
    changed = dict.fromkeys(keys, 0)
    by_kind: dict[str, dict] = {}
    for k, r in rows.items():
        b = by_kind.setdefault(r.get("kind") or "tooth", dict.fromkeys(keys, 0))
        h, v, z = (outs[name].get(k) or {} for name in ("hf", "vllm", "hf_base"))
        for fact, fields in r["target"].items():
            for field, val in fields.items():
                if field == EVIDENCE or r["mask"].get(fact, {}).get(field) is not None:
                    continue
                hv, vv, zv = (o[fact].get(field, MISSING) if isinstance(o.get(fact), dict) else MISSING
                              for o in (h, v, z))
                cells = [n, b] + ([changed] if hv != zv else [])
                for c in cells:
                    c["fields"] += 1
                    c["hf_eq_vllm"] += hv == vv
                    c["hf_eq_target"] += hv == val
                    c["vllm_eq_target"] += vv == val
                    c["base_eq_target"] += zv == val
                n["hf_missing"] += hv == MISSING
                n["vllm_missing"] += vv == MISSING
                n["base_missing"] += zv == MISSING
    rate = lambda c: {x: round(c[x] / c["fields"], 3) for x in keys[1:]} if c["fields"] else {}   # noqa: E731
    prompt = [(raw["hf"][k].get("n_prompt"), raw["vllm"][k].get("n_prompt_served")) for k in rows
              if k in raw["hf"] and k in raw["vllm"]]
    res = {"rows": len(rows), "outputs": {name: len(o) for name, o in raw.items()},
           "unparsed": {name: sum(v is None for v in o.values()) for name, o in outs.items()},
           "hf_hit_max_new": sum(bool(o.get("hit_max")) for o in raw["hf"].values()),
           "prompt_tokens_equal": sum(a == b for a, b in prompt), "prompt_tokens_compared": len(prompt),
           "prompt_tokens_diff_max": max((abs(a - b) for a, b in prompt if a is not None and b is not None), default=None),
           "all": n, "rates": rate(n), "adapter_changed": changed, "rates_adapter_changed": rate(changed),
           "by_kind": {kd: {**c, "rates": rate(c)} for kd, c in by_kind.items()}}
    (d / "compare.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select")
    s.add_argument("--rows", type=Path, required=True)
    s.add_argument("--cases", required=True)
    s.add_argument("--per-case", type=int, default=8)
    s.add_argument("--out", type=Path, required=True)
    for name in ("hf", "vllm"):
        p = sub.add_parser(name)
        p.add_argument("--sel", type=Path, required=True)
        p.add_argument("--root", type=Path, required=True, help="image root of the rows (VQA_SFT_ROOT)")
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--max-new", type=int, default=4096)
        if name == "hf":
            p.add_argument("--model", type=Path, required=True)
            p.add_argument("--adapter", type=Path, required=True)
        else:
            p.add_argument("--port", type=int, required=True)
    c = sub.add_parser("compare")
    c.add_argument("--dir", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.cmd == "select":
        select(a.rows, a.cases.split(","), a.per_case, a.out)
    elif a.cmd == "hf":
        run_hf(a.sel, a.model, a.adapter, a.root, a.out, a.max_new)
    elif a.cmd == "vllm":
        run_vllm(a.sel, a.port, a.root, a.out, a.max_new)
    else:
        compare(a.dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
