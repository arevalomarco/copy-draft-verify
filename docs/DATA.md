# Result formats (the contract between jobs and analysis)

Remote results land in `~/ss/runs/<job name>/` on the cluster; `cluster/ss pull <job name>` copies them to `experiments/results/<job name>/`, and the Slurm logs `~/ss/runs/<job name>.<job id>.log` to `experiments/results/<job name>/slurm/`. Paths below are relative to one job's results folder. Token ids are Qwen3 tokenizer ids. Positions count output tokens from 0 (the first generated token).

## Job cap (`results/cap/`, `h100/capture_job.sh`)

The design-independent H100 data for offline replay. Shapes follow `docs/FORMATS.md`; this section lists only what that file leaves open. Problems and prompts: `h100/data/split_prompts.json`, one entry per problem of `shared/split.json` with `id`, `kind`, `split`, `source` and either `text` (rendered with the chat template at run time, as Job H did) or `prompt_ids` (Job A's rendered prompts, used as they are; the chat template of their text reproduces them exactly).

```
cap/
  job.log, <stage>.done           stages in run order: reproduce, cost, tuning, validate, eval, heldout, grid
  reproduce/                      decoder.py at the settings of the recorded fixed-setting runs: three/<id>_s0.json, runs/, summary.md
  reproduce.json                  per problem and mean: copy_m8, three_8:2:15 and their ratio, new against h100/out/L10;
                                  recorded means; ratio_off; mismatch (|ratio_off| > 0.05)
  cost_h100_<node>.json           FORMATS section 2
  traces/<id>.npz, <id>.json      FORMATS section 1; tuning problems from stage tuning, held-out ones from stage heldout
  policy/                         synced in before the eval stage: policy_h100*.json (FORMATS section 4), fixed_h100.json, ready
  validate/, eval/, grid/         decoder.py --runs --timers outputs: three/<id>_s0.json (the per-problem record,
                                  summarize.py reads it), runs/<arm>/<id>.json and <id>.tokens.npy (FORMATS section 3),
                                  summary.md. validate: 6 longest tuning problems, cap 16000; eval: held-out, cap 32000;
                                  grid: every tuning problem and the full arm grid, cap 32000, until the time limit
```

Traces (`capture.py`): `t_plain` is seconds per plain step, timing marks included. `margin` is the target's best minus second-best noisy score (tempered logit plus Gumbel noise, over the top-k/top-p kept tokens); `inf` when one token is kept. Drafter arrays come from passes of `chunk` (16) rows over the true sequence, with the decoder's window cache selected exactly by position; the real decoder fills that cache in passes of 1 to m + 2 rows, so a sample can differ from the real run's at a bf16 near-tie. The `.json` adds `agree` (share of positions where each drafter array equals `tokens`), `sinkcap` and `drafter_slots` (the window cache's size, which sets the pass cost), `chunk`, `windows` and the drafters' paths, depths and revisions. A trace is done when its `.json` exists. A held-out trace reuses the evaluation's `plain` run (`plain_from` in its `.json`): `tokens` and `t_plain` come from that run and `margin` is NaN. `capture.py --dmargin` adds `dmargin_<name>_w<W>` (FORMATS section 4b: the drafter's best minus second-best noisy score at each teacher-forced position, float16, inf when one token is kept) without recomputing existing arrays; `computed_on` in the `.json` names the machine, device and dtype of each added array. `experiments/results/cap_local/traces/` holds copies of the pulled tuning traces with `dmargin` computed on the laptop CPU in fp32 (for fitting thresholds only; the H100 record comes from job eval2).

Costs (`cost.py`): every entry is one Stepper call (ids to the GPU, the pass, tokens to the host), median of `reps` calls taken in shuffled rounds. `verify` and `drafter` rows start at position L - 1; `kv` is the key count the pass reads (the target reads whole 1,024-token buckets; a drafter reads its whole window cache at any L, so `drafter` is measured at L = 8,192 and 32,768 only, and `sinkcap` is the tuning problems'). `plain` is the decode loop itself after a prefill of L random tokens. `overhead`: `lookup` and `index_update_per_token` by L on synthetic Zipf text (host-side dict index); `rollback` is 0 (rejected rows stay in the cache, masked, until overwritten); `host_per_cycle` per arm is the median cycle time not spent in lookup, drafter or verify calls, from a 512-token run of the first tuning problem.

Measured runs (`decoder.py --runs --timers`): arms `plain` (before), `copy:m<m>`, `three:<drafter>:<m>:<passes>:<maxt>`, `adaptive:<policy id>`, `plain_after`. A run's `.json` is written when the run ends and gets `speedup_vs_plain` (over the mean of the two plain runs) and `plain_drift` when the problem ends. `cycles` per arm:

| arm | keys |
|---|---|
| plain, plain_after | `pos`, `ms` (one entry per token) |
| copy | `pos`, `match_len`, `n_copy`, `passes` (0), `r`, `accepted`, `ms`, `ms_lookup`, `ms_verify` |
| three, adaptive | `pos`, `match_len` (the cycle-start lookup, which the first drafter pass reuses), `n_copy` and `n_copy_kept` (summed over the cycle's passes), `passes`, `r`, `accepted`, `drafter_rows` (rows over the cycle's drafter passes, catch-up included), `catchup` (catch-up passes), `acc` (FORMATS section 4, the value the action was chosen from), `act_copy`, `act_passes`, `act_maxt` (the action), `mu_last` (section 4b: the drafter's margin on its last own token; NaN without a margin gate), `ms`, `ms_lookup`, `ms_draft`, `ms_verify` |

An adaptive cycle with `passes` 0 is a copy draft with full verification (`n_copy_kept` 0). The drafter does not see such cycles; before its next pass it catches up on the committed tokens in passes of at most 17 rows (`decoder.CATCHUP`, `catchup_rows` in the run meta; `model/replay.py` prices the same), counted in `catchup`, `drafter_rows` and `ms_draft`. Copy-only cycles propose at most min(maxt, room) tokens; the decoder rejects a policy file whose copy-only cells have maxt < n_copy, whose `max_passes` is below a cell's passes, or whose `margin_copy` comes without `margin_stop`. Drafted arms run in the listed order on even-indexed problems of an invocation and reversed on odd ones (plain first and last), so steady node drift favours no arm. `ms_*` exist only with `--timers`; they need no extra GPU sync, since every pass already ends in one. `ms` minus the parts is the decoder's own bookkeeping.

## Job eval2 (`results/eval2/`, `h100/eval2_job.sh`)

Held-out evaluation of the policies in the snapshot's `model/out/policy/`, then the H100 margin record.
`cost_h100_<node>.json` (section 2 format, trimmed grid: verify r 1-32 x L 512-32K, drafters L10, base and L10lc
at W 1024 and 4096 with r 1, 4, 8, 16, plain by L) is measured first on every node the job runs on.
`heldout/` (cap 32000) and `validate/` (job cap's 6 validation problems, cap 16000) have job cap's decoder
layout (`three/`, `runs/<arm>/<id>.json` and `.tokens.npy`, `summary.md`); arms are `plain`, `copy:m<m>`,
`three:<drafter>:<m>:<p>:<t>`, `adaptive:<id>`, `adaptive:<id>@L10lc`, `plain_after`. `traces/` holds copies of
job cap's traces with `dmargin_{L10,base}_w{1024,4096}` computed on the H100. Job eval3 is the same script
with `SEED=1 STAGES=heldout`: `heldout_s1/`, every run JSON with seed 1.

## Job rtx (`results/rtx/`, `h100/rtx_job.sh`)

Drafter arrays on the texts of measured runs, for `model/heldout.py --drafts`. One folder per source runs folder
(`cap_eval/`, `eval2_heldout/`, `eval3_heldout_s1/`), then `<arm>/<id>.npz` for every arm but `plain_after`:
`tokens` (the run's tokens), `draft_<name>_w<W>` (int32) and `dmargin_<name>_w<W>` (float16) for L10 and L10lc
at W 1024 and 4096, defined as in the traces (teacher forced on the run's own tokens, 16-row passes, the run's
seed). Runs with identical tokens get identical files.
