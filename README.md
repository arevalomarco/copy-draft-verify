# Copy, Draft, Verify: three-level speculative decoding for long reasoning

Marco Arevalo, Bobby Costin, Abimalek Mekuriya. MIT 6.5940 (Fall 2026) final project. "The report" below
means our project report for that course.

**Demo:** https://arevalomarco.github.io/copy-draft-verify/ (a replay of real laptop runs; no install needed)

A reasoning model such as Qwen3-4B writes 10,000 to 30,000 tokens per answer, and when it serves one request at
a time every token costs one pass of the full model. This decoder commits several tokens per pass, using three
levels:

1. **Copy.** Long answers repeat themselves, so the decoder looks up the last few tokens in the answer so far
   and proposes the tokens that followed them. This costs no model pass.
2. **Draft.** A small drafter model reads the copied tokens, keeps the ones it would have written itself, and
   adds a token of its own.
3. **Verify.** The full model checks all proposed tokens in one pass and keeps exactly the ones it would have
   sampled itself.

All three levels sample with the same random numbers at each position, so the output is the full model's own
sample: the decoder is lossless. The repository contains the decoder for an Apple-silicon laptop (MLX) and for
an H100 (PyTorch), a measured cost model for both, and two ways of adapting the decoder during an answer.

Setup for every number below: Qwen3-4B with thinking on, batch size 1, temperature 0.6, top-p 0.95, top-k 20.
The laptop is an M3 Pro running the 4-bit model in MLX; the H100 runs bf16.

## Results

Speedup over plain decoding on held-out problems (geometric mean over problems):

| Device | Decoder | All | Math | Code |
|---|---|---|---|---|
| H100 | copy drafts (copy, then verify) | 1.73 | 1.80 | 1.67 |
| H100 | three levels, fixed setting | 1.64 | 1.91 | 1.43 |
| H100 | three levels with the confidence gate | 1.71 | 1.97 | 1.50 |
| Laptop | copy drafts | 1.36 | 1.38 | 1.33 |
| Laptop | three levels, fixed setting | 1.44 | 1.54 | 1.36 |
| Laptop | three levels with the confidence gate | 1.53 | 1.60 | 1.47 |

The H100 rows use 21 held-out problems (10 AIME 2024, 11 LiveCodeBench) run to 32,000 tokens; the laptop rows
use 18 of them, cut at 8,000 tokens.

The **confidence gate** is the adaptive decoder that works. After the drafter's first pass it looks at how sure
the drafter was of the token it just wrote, and skips the second drafter pass when it was unsure. Its speed
relative to a fixed setting, per problem, with 95% bootstrap intervals:

| Comparison | Device | Ratio |
|---|---|---|
| Gate over the best fixed setting (three levels) | Laptop | 1.061 [1.040, 1.086] |
| Gate over fixed three levels | H100, two seeds | 1.031 [1.016, 1.045] |
| Gate over copy drafts, the best fixed setting on the H100 | H100, two seeds | 0.985 [0.931, 1.042] |
| the same, math problems only | H100, two seeds | 1.098 [1.038, 1.147] |
| the same, code problems only | H100, two seeds | 0.892 [0.845, 0.943] |

On the H100 the gate improves three-level decoding on both math and code, but copy drafts stay faster on code,
because the H100 drafter was distilled on math only.

A second adaptive decoder, a **table policy** that picks the whole setting at the start of each cycle from the
context length, the copy's match length and the recent acceptance, ties the best fixed setting on the H100 and
gains about 4% on the laptop.

Two tools made these experiments possible and may be useful on their own:

- **A cost model with replay.** We measured what every kind of pass costs on each device, and recorded traces
  from which the speed of any setting can be predicted without running it. On held-out problems the prediction
  is within 1 to 2% on average.
- **A same-text comparison.** Two decoder settings write different (equally valid) answers to the same problem,
  which adds about 5% of noise to any measured speed ratio. Replaying one setting on the other's text removes
  most of it.

## Quick start: rerun the laptop result

Requirements: a Mac with Apple silicon and about 10 GB of free memory, and [uv](https://docs.astral.sh/uv/).
Everything else (Python 3.11, MLX 0.32.5, mlx-lm, numpy) is installed by `uv` on first use, and the two models
(`mlx-community/Qwen3-4B-4bit`, and `Qwen/Qwen3-0.6B`, quantized to 4 bits on load) are downloaded from Hugging
Face, about 3.5 GB. Plug in the laptop and close other GPU-heavy apps; the timings depend on the power state.

```bash
./run.sh            # 2 held-out problems (1 math, 1 code), cap 2,000 tokens, about 6 minutes
./run.sh --full     # the report's 18 held-out problems, cap 8,000 tokens, about 4 hours; resumes if stopped
./run.sh --check    # the fast tests only, no models
```

For each problem, in one process, it runs plain decoding, the best fixed three-level setting
(`model/out/policy/fixed_m3pro.json`), the confidence gate (`model/out/policy/policy_m3pro_mg_gate.json`) and
plain decoding again; the order of the two decoders is reversed on every second problem. It then prints tokens
per second, the speedups over the mean of the two plain runs, and gate over fixed, next to the recorded numbers.
On a chip other than the M3 Pro it first tunes an attention routing table (about 5 minutes). Output goes to
`mlx/out/run_sh/`.

The default run on an M3 Pro printed the table below. It ran on battery with other work on the machine and at a
2,000-token cap, so its numbers are below the recorded 8,000-token runs.

```
| problem | kind | tokens | plain t/s | fixed t/s | gate t/s | fixed x | gate x | gate/fixed | rec fixed x | rec gate x | rec gate/fixed |
|---|---|---|---|---|---|---|---|---|---|---|---|
| aime-2024-I-10 | math | 2000 | 41.9 | 61.4 | 62.9 | 1.467 | 1.503 | 1.024 | 1.504 | 1.581 | 1.052 |
| lcb-abc387_b | code | 2000 | 43.4 | 61.8 | 65.3 | 1.424 | 1.505 | 1.057 | 1.486 | 1.641 | 1.104 |
| geometric mean (2) | | | | | | 1.445 | 1.504 | 1.040 | 1.495 | 1.611 | 1.077 |

This run: gate over fixed 1.040, ahead on 2 of 2
Recorded (report): gate over fixed 1.061 [1.040, 1.086], ahead on 16 of 18 held-out problems
```

## Rerunning on an H100

The H100 experiments are Slurm jobs. `cluster/ss` pushes a code snapshot to a cluster over ssh, submits one
job, and pulls its results to `experiments/results/<name>/`. `cluster/env_torch.sh` builds the Python
environment the jobs use. Both are written for the cluster we used: to run elsewhere, change `HOST` and the
partition line in `cluster/ss` and the paths at the top of `cluster/env_torch.sh`. The jobs, in the order we
ran them:

```bash
cluster/ss submit cap   h100/capture_job.sh 06:00:00                # pass costs, traces, first held-out runs
cluster/ss submit eval2 h100/eval2_job.sh 05:00:00 LIMIT_S=18000    # held-out evaluation, seed 0
cluster/ss submit eval3 h100/eval2_job.sh 04:00:00 SEED=1 STAGES=heldout POLICIES=policy_h100_mg_gate.json STOP_S=600 LIMIT_S=14400   # seed 1
cluster/ss submit rtx   h100/rtx_job.sh 01:00:00                    # drafter samples on each run's own text, for the same-text comparison
cluster/ss pull <name>
```

Every job skips problems that are already done, so a preempted or resubmitted job resumes. Stages and output
formats are described in each job script's header, in `h100/README.md` and in `docs/`.

## Regenerating the analysis

The analysis is in `model/` (numpy only, runs on a CPU; `model/README.md` lists the scripts). The raw outputs
of the H100 jobs (about 600 MB) and the laptop's per-run token logs are not in the repository. What is:

- the laptop's cost grid `mlx/out/superrun/cost_m3pro.json` and its 21 tuning traces
  `mlx/out/superrun/traces/`, so the laptop decoders can be refitted (`model/compile.py`, `model/margin.py`,
  `model/gate_derive.py`);
- the per-problem summaries of every laptop held-out run, `mlx/out/superrun/heldout/summary/`;
- the fitted decoders `model/out/policy/` and every derived table `model/out/prelim/*.json`, including the
  measured and model-priced speed of every H100 and laptop held-out run (`heldout_<tag>.json`).

The final tables rebuild from those files alone:

```bash
uv run --python 3.11 --with numpy python model/final_tables.py
```

Every figure and number of the report comes from one script. It also reads the raw outputs of the H100 jobs
(pass costs, traces and per-run logs under `experiments/results/`), so it needs those and does not run from a
fresh clone. The raw outputs are available on request.

```bash
uv run --with numpy --with matplotlib python figures/superrun_figs.py --out <dir>
```

## Tuning and held-out problems

The split was fixed before any measurement (`shared/split.json`):

- **Tuning:** 10 AIME 2025 problems and 11 LiveCodeBench problems. Every setting, table and threshold was chosen
  on these.
- **Held-out:** 10 AIME 2024 problems and 11 other LiveCodeBench problems, used only for the reported results.
  The H100 ran all 21. The laptop ran 18 (`aime-2024-II-7`, `lcb_hard-0007` and `lcb_hard-0009` were not run).

No tuning or held-out problem is in any drafter's training data.

## Drafters

The laptop uses the stock `Qwen/Qwen3-0.6B` as its drafter. On the H100 that model is too slow next to free
copies, so `h100/drafters/L10` is a 10-layer version of it, pruned and then distilled on Qwen3-4B's own answers
to AIME problems (`h100/drafters/README.md`; the weights are stored with Git LFS). It is derived from
Qwen3-0.6B, which is released under the Apache 2.0 license.

`h100/drafters/L10lc` is that drafter fine-tuned further on code and on long answers by `h100/distill/`. It
closes most of the gap on code in preliminary runs. Its config, training log and acceptance table are here;
its weights (626 MB) are not, and are available on request.

## Repository layout

| Path | What it is |
|---|---|
| `run.sh` | the push-button rerun of the laptop result |
| `mlx/` | the laptop decoder (`decoder.py`), cost measurement, trace capture, and the demo (`demo/`) |
| `h100/` | the H100 engine and decoder, cost and trace capture, the Slurm jobs, the drafter and its distillation |
| `model/` | the cost model, replay, fitting of the two adaptive decoders, and the held-out analysis |
| `shared/` | the copy lookup both decoders use, and the tuning/held-out split |
| `figures/` | the script that makes the report's figures and numbers |
| `cluster/` | scripts to submit and pull Slurm jobs, and the environment the jobs source |
| `docs/` | the file formats of traces, cost grids, runs and policy files |
| `tests/` | the test suite |

Three names in the tree are working names from the project: `mlx/out/superrun/` holds the outputs of the final
round of laptop measurements, `model/out/prelim/` holds every derived table (including the final ones), and
the `rtx` job is the one that records drafter samples on each run's own text ("run text").

## Tests

```bash
tests/run.sh        # fast tests, no models, about a minute
tests/run.sh gpu    # also checks the MLX decoders against plain decoding with the real models (Apple silicon)
```

The fast tests cover the copy lookup, shared-noise sampling, the cost model, replay and the policy file
contract, using tiny random models on the CPU for the H100 decoder.

## Data and attribution

- **Problems.** The math problems are AIME problems, taken from the Hugging Face datasets
  `Maxwell-Jia/AIME_2024` (AIME 2024) and `di-zhang-fdu/AIME_1983_2024` (training traces), and the AIME 2025
  set of the test-time-speculation benchmark scripts. The code problems are from LiveCodeBench
  (`livecodebench/code_generation`). Problem statements appear in `h100/data/`, `mlx/data/`,
  `h100/distill/data/` and the demo's data files so that runs are reproducible; they belong to their authors
  and are not covered by this repository's license.
- **Models.** Qwen3-4B and Qwen3-0.6B are released by the Qwen team under the Apache License 2.0. The drafter
  in `h100/drafters/L10` is a modified version of Qwen3-0.6B (pruned to 10 layers, then distilled) and is
  distributed under the same license.
- **Code.** `h100/distill/sgl.py` is adapted from the test-time-speculation fork of SGLang (Apache License
  2.0); `cluster/env_sglang.sh` installs that fork.

## License

The code in this repository is released under the MIT license, see `LICENSE`, except where a file says
otherwise.
