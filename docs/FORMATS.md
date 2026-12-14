# Data formats: traces, cost grids, measured runs, policy files

These formats are the contract between the decoders (`mlx/`, `h100/`) and the analysis (`model/`);
`docs/DATA.md` adds the layout of each H100 job's results. Device tag `<dev>`: `h100` or `m3pro`. Laptop
outputs live in `mlx/out/superrun/`; raw H100 results pulled by `cluster/ss pull` land in
`experiments/results/<job>/` (gitignored).
Split: `shared/split.json` (fixed; never edit).

## 1. Trace: one file per problem, `traces/<id>.npz` (+ `traces/<id>.json` meta)

Arrays (N = generated tokens, plain decoding with the shared per-position noise, seed 0, T 0.6, top-p 0.95,
top-k 20, to end of answer or cap 32,000):

| key | dtype, shape | meaning |
|---|---|---|
| `prompt` | int32 [P] | prompt token ids |
| `tokens` | int32 [N] | plain output; `tokens[i]` is at absolute position P + i |
| `t_plain` | float32 [N] | wall seconds of the plain step that produced token i |
| `margin` | float16 [N] | target's best minus second-best noisy logit at step i (near-tie detector); NaN if unavailable |
| `draft_<name>_w<W>` | int32 [N] | drafter `<name>`'s sample for position i given the TRUE prefix (prompt + tokens[:i]), same noise, attention = prompt + last W tokens. `<name>` in `base` (stock 0.6B, 28 layers), `L10`, `L10lc` (plus any new drafter); W in 256, 1024, 4096 (1024 mandatory) |

Why this suffices: a tentative token survives verification only if every token before it was right, so the
drafter's k-th token on the surviving path is conditioned on the true prefix. Agreement runs of
`draft_* == tokens` therefore give the accepted length for any number of drafter passes, and the copy lookup is
a deterministic function of the prefix. Replay is exact with respect to the plain trajectory; real drafted
runs drift from it after the first multi-row rounding near-tie, which section 3 measures.

Meta JSON: `id`, `kind` (`math`/`code`), `split`, `seed`, `cap`, `finished` (`eos`/`cap`), `device`, `node`,
`engine`/library versions, drafter paths, wall time.

## 2. Costs: `cost_<dev>[_<node>].json`

```
{"device":..., "node":..., "versions":{...},
 "verify":  [{"r":1,"L":512,"ms":..,"p10":..,"p90":..,"n":..}, ...],      # full-model pass, r rows on L cached tokens
 "drafter": [{"name":"L10","layers":10,"W":1024,"r":1,"L":512,"ms":..,...}, ...],  # L = target context (window caps keys)
 "overhead":[{"what":"lookup","L":..,"ms":..}, {"what":"host_per_cycle","ms":..}, {"what":"rollback","r":..,"ms":..},
             {"what":"index_update_per_token","ms":..}],
 "plain":   [{"L":..,"ms":..}]}                                           # plain step by context
```

Grid: r in 1,2,3,4,6,8,12,16,24,32; L in 512,1K,2K,4K,8K,16K,24K,32K (warm, median of >= 30 reps after warmup,
randomized order, same process). Drafter: every name x W in 256,1024,4096 x r in 1,2,4,8,16 (L only where it
matters).

## 3. Measured decoder runs: `runs/<arm>/<id>.json`

Arms are timed back to back in one process with plain decoding before and after. Per run: `arm` (e.g.
`plain`, `copy:m8`, `three:L10:8:2:15`, `adaptive:<policy id>`), `tokens_per_s`, `speedup_vs_plain`,
`plain_drift`, `first_diff_vs_plain`, `n_tokens`, and `cycles`: parallel arrays, one entry per cycle:
`pos` (context length at cycle start), `match_len` (length of the matched n-gram the copy came from, 0 = no
hit), `n_copy` (copied tokens proposed), `n_copy_kept` (kept by the drafter, three-level only), `passes`
(drafter passes), `r` (rows verified), `accepted` (tokens committed, including the verifier's own), `ms`
(cycle wall time), and where cheap `ms_lookup`, `ms_draft`, `ms_verify`. Also save the run's output tokens
(`runs/<arm>/<id>.tokens.npy`) so drift (agreement with the plain trajectory, and copy/drafter statistics on
the drifted trajectory) is measurable.

## 4. Policy file: `policy_<dev>[_<drafter>].json` (written by `model/`, executed by both decoders)

Decided once per cycle, at cycle start, from three observables:

- `L`: context length (prompt + committed tokens);
- `g`: match length of this cycle's copy lookup (0 = no hit), capped at the last edge;
- `acc`: running acceptance, an exponential average (decay 0.9, start 0.5) over past cycles of
  accepted tentative tokens / proposed tentative tokens (cycles with no tentative tokens leave it unchanged).

```
{"id": "...", "device": "h100|m3pro", "drafter": "L10", "W": 1024, "fitted_on": "tuning",
 "L_edges": [2048, 4096, 8192, 16384],      # bin i = number of edges <= value (np.searchsorted side="right")
 "g_edges": [1, 2, 3, 4, 6, 8, 12, 16],
 "acc_edges": [0.3, 0.5, 0.7],
 "table": [[[ [n_copy, passes, maxt], ... per acc bin ], ... per g bin ], ... per L bin ]}
```

`n_copy` = copied tokens to propose (0 = none), `passes` = drafter passes (0 = copy drafts with full
verification only), `maxt` = cap on tentative tokens (rows verified = tentative + 1). A fixed setting is a table
with one cell. Decoder arm name: `adaptive:<id>`. The decoder must log `g`, `acc` and the chosen action per
cycle (section 3 `cycles`, extra arrays `acc`, `act_copy`, `act_passes`, `act_maxt`).

### 4b. Margin gate (the confidence gate, "draft until unsure"): optional keys in the policy file

Trace arrays: `dmargin_<name>_w<W>` float16 [N] = the drafter's best minus second-best noisy logit at each
teacher-forced position (inf when its sampling set is one token), same definition as the target's `margin`.

Policy keys: `"margin_stop": [theta per L bin]`, `"max_passes": P`, optional `"margin_copy": [theta per L bin]`.
In-cycle rule, after each drafter pass (which keeps the copied tokens equal to its samples and appends one own
token with margin mu):
- the own token is always appended (subject to `maxt`);
- if mu < theta(L), or tentative tokens reached `maxt`, or passes reached `max_passes`: stop and verify;
- otherwise run another pass (with a new copy lookup from the extended suffix).
`margin_copy`: a copied token the drafter agrees with is kept only if the drafter's margin at that position is
>= theta_copy(L); the copy is cut at the first token that fails.
The table's `passes` entry becomes the minimum number of passes (0 still means copy drafts only); `maxt` still
caps tentative tokens. Per-cycle log adds `mu_last` (the stopping margin). Arm name stays `adaptive:<id>`.
