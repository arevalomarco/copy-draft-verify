# h100: three-level decoding on an H100

This folder holds the PyTorch version of the decoder, the scripts that measure pass costs and record traces
for offline replay, the Slurm jobs that produced the H100 results, the distilled drafter, and its further
distillation (`distill/`).

## What runs

`Qwen/Qwen3-4B` in bf16, batch 1, one H100, T = 0.6, top-p 0.95, top-k 20, in the PyTorch engine `engine.py`
(Qwen3 on a preallocated cache, every pass a CUDA graph, Gumbel noise keyed by seed, position and token id).

`decoder.py` is the PyTorch counterpart of `mlx/decoder.py`. A setting `m:passes:maxt` fixes the number of
copied tokens, the number of drafter passes and the cap on tentative tokens. One cycle:

1. Copy lookup (`../shared/lookup.py`, the same index as the laptop decoder) proposes up to `m` tokens.
2. The drafter runs one pass over the tokens it has not processed and the copied tokens. It keeps the copies
   equal to its own samples and adds one token of its own. Steps 1 and 2 repeat `passes` times, or until
   `maxt` tentative tokens.
3. The 4B verifies every tentative token in one pass, commits the prefix equal to its own samples and adds one
   token of its own.

The drafter has its own cache: the prompt plus the last 1,024 tokens, in a ring buffer of 1,536 slots, so a
drafter pass reads the same number of keys at any context length. Both models draw the same noise at a
position, so a tentative token is kept only if it is the token the 4B samples there.

With `--policy`, the decoder runs a table policy or the confidence gate from a policy file
(`../docs/FORMATS.md` section 4) instead of a fixed setting.

| File | What it is |
|---|---|
| `engine.py` | the Qwen3 forward pass on a preallocated cache, the per-position Gumbel sampler, CUDA graphs |
| `decoder.py` | plain decoding, copy drafts with full verification, and the three-level decoder, timed in one process |
| `cost.py` | pass costs of the 4B by rows and context, of each drafter by rows and window, and per-cycle overheads |
| `capture.py` | replay traces: plain decoding with step times and sampler margins, and every drafter teacher-forced over it |
| `eval_args.py` | the `decoder.py` arguments for an evaluation from a folder of policy files |
| `summarize.py`, `by_position.py` | tables of a run folder, and speedup by output position |
| `test_replay.py` | the replay contract on tiny random models (CPU) |
| `job.sh`, `capture_job.sh`, `eval2_job.sh`, `rtx_job.sh` | the Slurm jobs (below) |
| `data/` | `aime30.json` (the 30 AIME 2024 problems) and `split_prompts.json` (the prompts of every tuning and held-out problem) |
| `drafters/` | the distilled drafters (`drafters/README.md`) |
| `distill/` | the further distillation of `L10` on code and long answers (`distill/README.md`) |
| `out/L10/three/` | one JSON per problem from the earlier fixed-setting runs (below) |

## The drafters

At batch 1 on an H100 a pass costs roughly in proportion to the layers it runs, not the bytes it reads, so the
stock `Qwen/Qwen3-0.6B` (28 layers against the 4B's 36) costs 0.56 of a full pass, against 0.24 on the laptop.
The H100 decoder therefore uses a drafter with fewer layers.

| name | what | pass cost (4K context) |
|---|---|---|
| `base` | stock `Qwen/Qwen3-0.6B`, 28 layers | 0.56 of a 4B pass |
| `L10` | 0.6B pruned to 10 layers, then distilled | 0.22 |
| `L10lc` | `L10` fine-tuned further on code and long answers (`distill/`) | 0.22 |

`drafters/L10` holds the weights (through Git LFS); `drafters/README.md` says how it was made: greedy layer
pruning, then distillation on Qwen3-4B's own sampled traces of the 16 AIME 2024 training problems and 354
AIME 2012 to 2023 problems, with the 4B's sampling distribution as the soft target and the same
prompt-plus-window attention the drafter runs with. On the held-out problems its tokens equal the 4B's at 0.75
of positions, measured offline. A 14-layer variant (0.29 of a full pass) was also distilled and tried; it is
not in this repository.

## The earlier fixed-setting runs

`job.sh` runs the decoder at five fixed settings on the 10 test problems of the AIME 2024 split the drafter
was distilled under (`data/aime30.json`), to the end of the answer or 16,000 tokens. Per problem, in one
process: plain decoding, copy drafts with full verification (8 copied tokens), the three-level settings
8:2:15, 8:3:15, 8:4:15, 2:3:8 and 0:3:8, then plain decoding again. Speedups are against the mean of the two
plain runs of that problem. `out/L10/three/` has one JSON per problem for `L10`; 7 of the 10 problems
finished.

| drafter | problems | copy drafts | best three-level setting | three levels over copy drafts, per problem [95%] | ahead on |
|---|---|---|---|---|---|
| `L10` | 7 | 1.73x | 1.86x (8:2:15) | 1.08 [1.05, 1.11] | 7 of 7 |

- With the distilled drafter, three levels are 8% faster than copy drafts on the H100, and ahead on every
  problem finished. The offline replay made before these runs predicted 10 to 13%.
- The best setting on every finished problem is 8 copied tokens and 2 drafter passes. A third and fourth
  drafter pass add tentative tokens but lower the speedup.
- The drafter without copies (0:3:8) is slower than copy drafts on every problem (1.48x against 1.73x). On the
  H100 the copies carry more of the gain than on the laptop.

These runs pick the setting on the same problems they report it on. The report's results come from the
held-out evaluation below, with settings and policies fitted on the tuning problems.

## Running

The jobs are submitted with `../cluster/ss`, which pushes a code snapshot to the cluster, submits the job and
pulls its results to `experiments/results/<name>/` (`../README.md`).

```bash
cluster/ss submit H_L10 h100/job.sh 03:30:00 DRAFTER=L10
```

`DRAFTER` is `L10` (a folder of `drafters/`), `base`, a path, or an HF repo; it defaults to the stock
`Qwen/Qwen3-0.6B`. `python h100/summarize.py <run dir> ...` prints the tables.

```bash
cluster/ss submit cap h100/capture_job.sh 06:00:00
```

The cap job records the data for offline replay and runs the held-out evaluation on the same node: a
reproduction of two of the earlier fixed-setting runs, pass and overhead costs (`cost.py`), plain traces to
32,000 tokens with every drafter's teacher-forced samples (`capture.py`), short validation runs, the held-out
comparison of copy drafts, the best fixed three-level setting and the fitted policies (`decoder.py --policy`),
and the full measured tuning grid in the time left. Stages and formats: `capture_job.sh`, `../docs/DATA.md` and
`../docs/FORMATS.md`.

```bash
cluster/ss submit eval2 h100/eval2_job.sh 05:00:00 LIMIT_S=18000
cluster/ss submit eval3 h100/eval2_job.sh 04:00:00 SEED=1 STAGES=heldout POLICIES=policy_h100_mg_gate.json STOP_S=600 LIMIT_S=14400
cluster/ss submit rtx h100/rtx_job.sh 01:00:00
```

The eval2 and eval3 jobs are the held-out evaluation of the report (seeds 0 and 1: plain, copy drafts, fixed
three levels and the confidence gate, each with `L10` and, once the dist job has written it, `L10lc`). The rtx
job computes the drafters' samples on every held-out run's own text for the same-text comparison. `L10lc`
comes from the dist job (`distill/README.md`). The order and the analysis are in `../README.md`.

## Caveats

- The results in `out/` were produced on the cluster by an earlier copy of this decoder that is not in this
  repository. The copy here is repackaged to stand alone; on a local smoke test it gives identical pass, cycle
  and acceptance counts. `job.sh` has not itself been run on the cluster. `../cluster/env_torch.sh` provides only
  `Qwen/Qwen3-4B`: the stock 0.6B must already be in the node's Hugging Face cache (the runs used revision
  c1899de).
- Speeds are only comparable within one node. Every speedup here is a ratio of runs made back to back on one
  node, and a preempted job resumes a problem only if it restarts on the same node.
- `plain_drift` in each JSON is plain decoding after the drafted runs over plain decoding before them. It is
  within 1.6% on every `L10` problem.
- In bf16 a multi-row pass rounds differently from a one-row pass, so after the first near-tie the drafted
  runs are different samples from the same distribution (`first_diff_vs_plain` in each JSON).
- Drafter paths in the JSONs are shortened to the distillation run's folder: `d4/big_L10/model` is
  `drafters/L10`.
