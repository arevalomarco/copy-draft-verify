# distill: a drafter fine-tuned on long traces and on code

## Question

`../drafters/L10` (10 layers, distilled from Qwen3-0.6B) agrees with Qwen3-4B on 0.75 of held-out AIME positions
but 0.57 on LiveCodeBench, and its training traces never reached deep positions. Does fine-tuning it on code
traces and on traces to 32K raise acceptance on code and at long positions without losing math?

## What runs

One H100 job (`job.sh`, submitted as `dist`), six restartable stages:

1. `prep.py problems`: the problem list. Evaluation problems (`shared/split.json`, prompts in
   `data/eval_prompts.jsonl`) first, then AIME 2012 to 2023 (354 problems, `di-zhang-fdu/AIME_1983_2024`)
   interleaved with LiveCodeBench (`livecodebench/code_generation`, 400 problems, release 1) minus every
   evaluation id, every contest of an evaluation problem (abc301 to abc307, abc387 to abc389), and any
   statement found in an evaluation prompt. The exclusions are written to `problems.jsonl.exclusions.json`.
2. `gen.py`: Qwen3-4B's sampled traces (bf16, T 0.6, top-p 0.95, top-k 20, thinking on) from one batched
   SGLang server, to the end of the answer or 32,000 tokens, within a fixed time budget (60 minutes, set in `job.sh`).
   Streams still open at the deadline are kept as prefixes (`finished: "time"`).
3. `targets.py`: one 4B prefill per trace (`../engine.py`): at every position, the distribution the 4B's
   sampler draws from (top-20 after temperature and top-p) and the token it samples with the shared
   per-position noise.
4. `train.py train`: from L10's weights, cross-entropy against those distributions on windows of the prompt
   plus up to 1,024 generated tokens with true position ids. Half the windows come from all traces, a quarter
   from code, a quarter start at generated token 8,192 or later. Learning rate 2e-5, cosine, schedule sized
   to the training budget (at most 80 minutes, set in `job.sh`). Every 400 steps: acceptance on the tuning traces; the best step (mean of math and
   code) is kept.
5. `train.py eval`: L10 and the best step on the tuning and held-out traces; `acceptance.md`, `acceptance.json`
   and the drafter folder `L10lc/` in the run directory.
6. `../decoder.py`: an early look at held-out decoding on the same node (plain, copy drafts, 8:2:15 with each
   drafter, plain again) until the time limit, one JSON per finished problem in `decode/`. The full held-out
   comparison is run by the cap and eval2 jobs (`../README.md`).

Acceptance is the share of positions where the drafter, run as the decoder runs it (`../decoder.py`
`WindowQwen3`: the prompt plus the last 1,024 tokens) on the recorded prefix, samples the token the 4B samples
with the same noise. The training data never contains an evaluation problem; the held-out traces are read
only by stage 5.

## Running

```bash
cluster/ss submit dist h100/distill/job.sh 04:00:00
cluster/ss log dist
```

Stages 1 and 2 run in the SGLang environment (`../../cluster/env_sglang.sh`), the others in the PyTorch one
(`../../cluster/env_torch.sh`). `sgl.py` starts, queries and stops the SGLang server for stage 2.

On the cluster, targets and checkpoints are written to `~/orcd/scratch/ss/distill/dist/` (about 1 GB, not
pulled); traces, logs and results to `~/ss/runs/dist/`. `STAGES=train+eval` reruns only those stages (delete
their `.done_*` markers).

## Differences from the original distillation

The trainer that made `L10` and its trace set are not in this repository, so this is a new trainer written
from `../drafters/README.md`. The old 4.6M-token set is replaced by the regenerated AIME 2012 to 2023 traces
(the same problems and sampler, longer cap).
