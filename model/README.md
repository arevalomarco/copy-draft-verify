# model: cost model, replay and policies

Pure numpy, runs on the CPU: `uv run --python 3.11 --with numpy python model/<script>.py ...`. Each script's
docstring has its exact command line and says what it writes; outputs go to `out/policy/` (policy files the
decoders read) and `out/prelim/` (JSON tables; several scripts also append a section to `out/prelim/prelim.md`,
a local notes file that is not committed). Inputs are the cost grids and traces of `mlx/out/superrun/`
(committed) and `experiments/results/` (H100, not committed); formats in `../docs/DATA.md` and
`../docs/FORMATS.md`.

| Script | What it does |
|---|---|
| `costmodel.py` | pass costs from a cost grid, exact with interpolation or a fitted form |
| `data.py` | loads traces and per-position features (copy matches, drafter agreement, loops) |
| `replay.py` | prices any policy on a trace: the cycles both decoders would run and their cost |
| `policy.py` | rate-optimal (Dinkelbach) threshold and plug-in policies, best fixed setting, bootstrap ratios |
| `compile.py` | fits the table policy and the best fixed settings on tuning traces, writes `policy_<dev>.json`, `fixed_<dev>.json` |
| `margin.py`, `gate_rule.py`, `gate_derive.py` | the confidence gate: fit of the margin thresholds, the corrected rule, the thresholds derived from the rate-optimal condition |
| `calibrate.py` | per-pass offsets for a node other than the one the cost grid was measured on |
| `heldout.py` | held-out runs: measured vs model-priced speedups and the same-text comparison, writes `heldout_<tag>.json` |
| `final_tables.py` | the report's tables from the `heldout_<tag>.json` files, writes `final_tables.json` |
| `stats.py`, `three.py`, `headroom.py`, `node_vs_task.py`, `margin_device.py` | trace statistics and diagnostics |
| `bound.py`, `upper.py` | best table found per context bin, and the upper estimate of any cycle-start policy's gain |
| `prelim.py` | the first dry run, on the data that existed before the trace captures (needs earlier cluster outputs that are not in this repository) |

The shipped laptop gate, `out/policy/policy_m3pro_mg_gate.json`, was fitted on the 11 laptop tuning traces that
had drafter margins when the held-out runs started (their ids are in `out/prelim/margin_m3pro.json`).
`out/prelim/margin_m3pro21.json` is a later refit on all 21 traces; it gives somewhat different thresholds and
was not run on the device. Running `margin.py` on the committed traces therefore reproduces the refit, not the
shipped file. `out/policy/cap/` is the first H100 fit, kept because the figure script reads its report.

Order used for the report: `compile.py` and `margin.py --write` on tuning traces (policies), the held-out runs
on each device, `heldout.py` per run set (tags `cap`, `eval2`, `eval3`, `m3pro`), then `final_tables.py`.
Tests: `../tests/test_model.py`, `../tests/test_policy.py`.
