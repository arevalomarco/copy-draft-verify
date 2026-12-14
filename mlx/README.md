# mlx: three-level decoding in MLX on a laptop

Copy drafts, then a small drafter (4-bit Qwen3-0.6B with a sliding-window KV cache), then one verification
pass of the 4-bit Qwen3-4B. All three levels sample with the same per-position noise (the sampler in
`models.py`), so every committed token is the one plain decoding samples at that position (up to the rounding
of a multi-row pass).

The held-out comparison of the confidence gate with the best fixed setting, which is the laptop result of the
report, is rerun by `../run.sh` (see `../README.md`). `run.sh` in this folder reruns the earlier
fixed-setting runs and measures the laptop cost grid:

    zsh mlx/run.sh

It takes about 100 minutes on an idle machine. It tunes the attention routing for the chip, runs plain
decoding, copy drafts (1, 2 and 4 copied tokens) and four three-level settings on the 8 development prompts
at 2,500 tokens, once with stock and once with tuned attention routing (`out/decoder3_stock/`,
`out/decoder3_auto/`, with tables in `out/decoder3_<routing>.md`), then measures whole-pass row costs and the
pass-cost grid (`out/superrun/cost_m3pro.json`).

| File | What it is |
|---|---|
| `decoder.py` | plain decoding, copy drafts with full verification, and the three-level decoder, timed in one process; `--runs` writes each run with its per-cycle log and tokens; `--policy` runs table and margin-gate policies (`adaptive:<id>` arms); `--prefix_from/--at` starts every arm after a recorded trace's first N tokens; `--reverse` reverses the drafted arms' order |
| `attn_routing.py` | times stock and padded multi-row attention per shape on this chip and routes each pass to the faster one |
| `models.py` | the sampler, the sliding-window cache, model loading |
| `cost.py` | pass costs of the 4B by rows and context, of each drafter by rows and window, and per-cycle overheads |
| `capture.py` | replay traces: plain decoding with step times and sampler margins, and every drafter teacher-forced over it |
| `summarize.py` | tables of a `decoder.py` output folder |
| `traces.py` | the recorded laptop traces in `data/`, loadable without MLX |
| `diag/routing_check.py`, `diag/row_cost.py` | whole-pass row costs with stock and tuned attention, and where the cost of extra rows comes from |
| `prompts.py`, `data/` | prompts (`prompts.problems`: every problem id), recorded traces and timings (the copy lookup is `../shared/lookup.py`) |
| `demo/` | the browser replay of one problem decoded several ways (`demo/README.md`) |

Drafters are named as in `models.DRAFTERS`: `base` (stock Qwen3-0.6B) and `L10` (the distilled drafter in
`../h100/drafters/`, quantized to 4 bits on load). The offline replay and cost-model fit live in `../model/`.
The data behind the report's laptop numbers (costs, traces, measured runs) is in `out/superrun/`, in the
formats of `../docs/FORMATS.md`:

| Path | What it is |
|---|---|
| `reproduce.json` | the earlier fixed-setting result rerun (three levels over copy drafts, 2 prompts, within 1.1% of the record) |
| `cost_m3pro.json` | timed pass costs: the 4B at 18 row counts and 8 contexts to 32K, three drafters at three windows, overheads |
| `traces/` | 21 tuning traces at cap 8,000 (aime2025-0008 to 32,000, lcb_hard-0000 and aime2025-0004 to their end) |
| `heldout/summary/` | per-problem summaries of the timed held-out runs at cap 8,000: plain, fixed three-level, table and gate policies |
| `position/` | arms timed after the first N tokens of the long traces (N = 2K, 8K, 16K), with a 14-layer distilled drafter that is not in this repository |
| `gate_check_*.json` | the gate arm's cycles against `../model` replay on one tuning problem |

The raw per-run outputs (`heldout/runs/`, `runs_position/` and the others listed in `../.gitignore`) stay
local. Each arm's text drifts from plain decoding after the first multi-row rounding near-tie, so a measured
ratio between two arms compares two different texts; every arm's tokens are saved so that a same-text ratio
can be computed. Trace step times (`t_plain`) were taken on a shared machine (`t_plain_timed: false`); the
timed pass costs are in `cost_m3pro.json`.

Measured on an M1 Max (32 GB), 8 development prompts, 2,500 tokens: copy drafts (1 token) 1.01x plain decoding;
three levels 0.91x. Extra rows are expensive on that chip (a 2-row pass costs 1.5 one-row passes), which the
M3 Pro does not share; all laptop results in the report are from the M3 Pro, and the M1 Max measurements are not included here.
