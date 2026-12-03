# Removed conda environments (2026-12-01)

Five environments of the earlier `cbct-vlm-transfer` project, not used by partial-refs, deleted from
`~/miniconda3/envs/` to free space. Specs kept here to rebuild them if ever needed:

- `<name>.yml` — `conda env export --no-builds` (conda + pip packages)
- `<name>.pip.txt` — `pip freeze` of the environment's own Python

Rebuild: `conda env create -n <name> -f <name>.yml` (drop the `prefix:` line). Three of them had the
`cbct-vlm-transfer` repository installed in editable mode (`-e /msc/home/ssingh54/cbct-vlm-transfer`); reinstall it
with `pip install -e` from that repository.

| env | Python |
|---|---|
| cbctvlm-core | 3.11.15 |
| cbctvlm-m3d | 3.11.16 |
| cbctvlm-med3dvlm | 3.12.14 |
| cbctvlm-medgemma | 3.11.16 |
| cbctvlm-radfm | 3.12.14 |
