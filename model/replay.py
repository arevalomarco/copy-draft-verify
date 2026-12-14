"""Price any policy on plain traces: the cycles h100/decoder.py and mlx/decoder.py would run, and their cost.

Cycle semantics (both decoders, `three` and `drafted`/`copy_full`): at cycle start c (= len(ctx)) the copy
index is advanced to c. Copy only (passes = 0): propose full[j : min(j + m, c, j + room)], commit the agreeing
prefix plus the target's own token. Three levels: while passes remain and the tentative list is shorter than
lim = min(cap, room), match the suffix of ctx + tent against the index (still at c), propose
cur[j : min(j + m, c, j + lim - len(tent) - 1)], feed the drafter its unprocessed head plus the copies, keep
the copies equal to its samples and append its own token; then verify 1 + len(tent) rows and commit the
agreeing prefix plus one. room = n_tokens - generated - 1. The drafter's processed prefix after a cycle is
min(dv, c + b), so the next head is 2 tokens after a fully accepted cycle and 1 otherwise.

Exactness: committed tokens and cycle boundaries are exact, since a tentative token counts only if all
before it were right, and those were sampled on the true prefix (FORMATS.md section 1). After the first
wrong tentative token the drafter sees a prefix the trace does not contain. Those passes are still run and
priced, with rows = 1 + copies proposed by the lookup on the last known suffix, and `err_keep` copies kept
per pass (0 by default: a lower bound on r; err_keep = m gives the upper bound). The policy file's running
acceptance acc (accepted / tentative) inherits this: exact for copy-only cycles and for cycles whose drafter keeps
no copy after the first wrong token, otherwise an upper bound.

Where the two decoders differ (none changes the committed tokens of a given trajectory):
  - noise: the H100 engine's Gumbel noise and MLX's sampler are keyed differently, so each device has its own
    plain trajectory; traces are per device.
  - drafter window: H100 attends to the prompt plus positions (q - W, q] exactly (ring + mask); MLX's
    WindowCache keeps the sink plus between W and W + 1,024 recent slots depending on when it last compacted,
    so an MLX draft array at "W" is the drafter's sample with exactly W recent keys only up to that slack.
  - rollback: MLX trims both caches after a rejection (cost `rollback` in the cost file); the H100 overwrites
    stale slots and pays nothing.
  - lookup: MLX runs the match on every drafter pass even when m = 0; the H100 only when m > 0 and there is
    room for a copy. Same proposals; the lookup count differs.
  - rounding: bf16 multi-row passes (H100) and 4-bit MLX kernels (with optional attention routing) round
    differently from one-row passes, so real drafted runs drift from the plain trajectory after a near-tie.
"""

from dataclasses import dataclass, field

import numpy as np
from data import Lookup, features

H100_CATCHUP = 17  # rows per drafter catch-up pass in h100/decoder.py (its CATCHUP; tests check they agree)

EDGES = (0, 2048, 4096, 8192, 16384, 32768)  # position bins of generated tokens (the last is open)


@dataclass(frozen=True)
class Action:
    m: object = 0  # copies proposed per pass: an int, or a tuple indexed by the pass's match length g
    passes: int = 0  # drafter passes (0 = copy drafts with full verification)
    cap: int = 0  # most tentative tokens (three levels)
    drafter: tuple = None  # (name, W)
    theta: float = None  # FORMATS.md 4b margin_stop: after >= passes passes, stop once the own token's margin < theta
    max_passes: int = 0  # 4b max_passes (with theta set; passes is then the minimum)
    theta_copy: float = None  # 4b margin_copy: keep an agreeing copy only if the drafter's margin there >= theta_copy

    def m_of(self, g):
        return self.m[g] if isinstance(self.m, tuple) else self.m


@dataclass
class State:
    """What a policy may observe at cycle start."""
    L: int  # context length (prompt + generated)
    gen: int  # generated tokens so far
    g: int  # match length of the copy lookup at L (0 = no hit)
    loop: bool  # causal loop flag (data.loops)
    tok_per_cycle: float  # running mean of committed tokens per cycle (EWMA)
    copy_rate: float  # running fraction of proposed copies the target committed (EWMA)
    dist: int  # L minus the copy source position (0 = no hit)
    nd: int  # distinct tokens seen after the matched gram (ambiguity; 0 = no hit)
    prev_full: bool  # the previous cycle proposed copies and the target accepted all of them
    same_src: bool  # this match continues the previous cycle's copy source
    acc: float  # FORMATS.md section 4: EMA (decay 0.9, start 0.5) of accepted / proposed tentative tokens


@dataclass
class Run:
    id: str
    kind: str
    P: int
    N: int
    pos: list = field(default_factory=list)  # context length at cycle start
    g: list = field(default_factory=list)
    n_copy: list = field(default_factory=list)  # copies proposed (all passes)
    kept: list = field(default_factory=list)  # copies kept by the drafter (three levels)
    passes: list = field(default_factory=list)
    lookups: list = field(default_factory=list)
    r: list = field(default_factory=list)  # rows verified
    acc: list = field(default_factory=list)  # tokens committed
    drafter: list = field(default_factory=list)
    states: list = field(default_factory=list)  # the State each cycle's policy saw
    dvalid: list = field(default_factory=list)  # drafter's processed prefix at cycle start
    catchup: list = field(default_factory=list)  # catch-up drafter passes per cycle
    prow_cycle: list = field(default_factory=list)  # one entry per drafter pass: its cycle
    prow: list = field(default_factory=list)  # rows of that pass
    psamp: list = field(default_factory=list)  # rows it samples (copies + 1)

    def arrays(self):
        return {k: np.asarray(getattr(self, k)) for k in ("pos", "g", "n_copy", "kept", "passes", "lookups", "r", "acc")}


class _Cur:
    """full[:e] + [w] without copying, for a lookup on a suffix that ends in a known wrong token."""

    def __init__(self, full, e, w):
        self.full, self.e, self.w = full, e, w

    def __getitem__(self, s):
        return [self.w if i == self.e else self.full[i] for i in range(*s.indices(self.e + 1))]


def _agree(full, j, c, n, end):
    a = 0
    while a < n and c + a < end and full[j + a] == full[c + a]:
        a += 1
    return a


def cycle(full, end, D, lk, c, dvalid, act, room, err_keep=0, catchup=0, M=None):
    """One cycle from c. catchup > 0 (H100): a drafter left behind by copy-only cycles first catches up in passes
    of at most `catchup` rows until 2 tokens remain; 0 (MLX): the first pass takes the whole backlog.
    M: the drafter's margin on the true prefix (needed when act.theta or act.theta_copy is set), FORMATS.md 4b. A
    token sampled off the trace has an unknown margin; the rule then never stops on it (no gain is credited there).
    Returns (b, (rows fed, rows sampled, is catch-up) of each drafter pass, r, copies proposed, copies kept, g at c,
    lookups, new dvalid). b = tentative (or copied) tokens the target accepts; it commits min(b + 1, end - c)."""
    lk.advance(c)
    if act.passes == 0:
        j, g = lk.match(c, 1)
        dl = min(act.m_of(g), c - j, room) if (j is not None and room > 0) else 0
        return _agree(full, j, c, dl, end), [], 1 + dl, dl, 0, g, 1, dvalid
    lim = min(act.cap, room)
    t, ok, used, dv, err = 0, True, 0, dvalid, None
    rows, ncopy, kept, g0, nlook, err_d = [], 0, 0, None, 0, None
    while catchup and c - dv > 2:
        ch = min(c - 2 - dv, catchup)
        rows.append((ch, ch, True))
        dv += ch
    top = max(act.passes, act.max_passes) if act.theta is not None else act.passes  # as the decoder loops
    while used < top and t < lim:
        p = c + t
        cap = lim - t - 1
        if ok:
            j, g = lk.match(p, 1)
            nlook += 1
            g0 = g if g0 is None else g0
            m = act.m_of(g)
            dl = min(m, c - j, cap) if (m and j is not None and cap > 0) else 0
            a = 0
            while a < dl:
                q = p + a
                s = D[q] if q < end else -1
                if full[j + a] != s or (act.theta_copy is not None and q < end and M[q] < act.theta_copy):
                    break
                a += 1
                if q >= end or s != full[q]:
                    ok, err = False, q  # the drafter kept a wrong copy; what follows is off the trace
                    a += min(err_keep, dl - a)
                    break
            own = p + a if ok else None
            if ok:
                q = p + a
                if q >= end or D[q] != full[q]:
                    ok, err = False, q
                    if q < end:
                        jj, gg = Lookup.match(_Shadow(lk, _Cur(full, q, int(D[q]))), q + 1, 1)
                        err_d = (jj, act.m_of(gg))
        else:
            own = None
            m_e = err_d[1] if err_d else 0
            dl = min(m_e, c - err_d[0], cap) if (err_d and err_d[0] is not None and m_e and cap > 0) else 0
            a = min(err_keep, dl)
            nlook += 1
        rows.append((p - dv + dl, dl + 1, False))
        ncopy += dl
        kept += a
        dv = p + a
        t += a + 1
        used += 1
        if act.theta is not None and used >= act.passes and own is not None and own < end and M[own] < act.theta:
            break
    b = t if ok else err - c
    return b, rows, 1 + t, ncopy, kept, (g0 or 0), nlook, min(dv, c + b)


class _Shadow:
    """The lookup's index with another context, for one match call."""

    def __init__(self, lk, ctx):
        self.d, self.ctx = lk.d, ctx


def replay(tr, policy, n_tokens=None, err_keep=0, ewma=64, catchup=0):
    """Walk the plain trajectory under `policy` (callable State -> Action; optional .update(state, act, b,
    committed, n_copy)). n_tokens: the run's cap (default: the trace length if it hit its cap, else no
    limit, as a run to EOS). catchup: see cycle()."""
    full = tr["prompt"] + tr["tokens"]
    P, end = len(tr["prompt"]), len(full)
    if n_tokens is None:
        n_tokens = end - P if tr.get("finished") == "cap" else 1 << 30
    f = features(tr)
    lk = None
    run = Run(tr["id"], tr.get("kind"), P, end - P)
    c, dvalid = P, P - 1
    tpc, crate, beta = 2.0, 0.3, 1.0 / ewma
    upd = getattr(policy, "update", None)
    prev_full, prev_next, acc = False, -2, 0.5
    while c < end:
        i = c - P
        j0 = int(f["J"][i])
        st = State(c, i, int(f["G"][i]), bool(f["loop_causal"][i]), tpc, crate, c - j0 if j0 >= 0 else 0,
                   int(f["ND"][i]), prev_full, j0 >= 0 and j0 == prev_next, acc)
        act = policy(st)
        D = None
        if act.passes:
            arr = tr["draft"][act.drafter]
            D = _Offset(arr, P)
            Mg = _Offset(tr["dmargin"][act.drafter], P) if (act.theta is not None or act.theta_copy is not None) else None
        room = n_tokens - i - 1
        run.dvalid.append(dvalid)
        if act.passes == 0:  # the copy table holds exactly this cycle's lookup (index advanced to c)
            g = st.g
            dl = min(act.m_of(g), c - int(f["J"][i]), room) if (g and room > 0) else 0
            b, rows, r, ncopy, kept, nlook = min(int(f["A"][i]), dl), [], 1 + dl, dl, 0, 1
        else:
            lk = lk or Lookup(full, P)
            b, rows, r, ncopy, kept, g, nlook, dvalid = cycle(full, end, D, lk, c, dvalid, act, room, err_keep, catchup, Mg)
        com = min(b + 1, end - c)
        k = len(run.pos)
        run.pos.append(c)
        run.g.append(g)
        run.n_copy.append(ncopy)
        run.kept.append(kept)
        run.passes.append(sum(not x[2] for x in rows))
        run.lookups.append(nlook)
        run.r.append(r)
        run.acc.append(com)
        run.drafter.append(act.drafter)
        run.states.append(st)
        run.prow_cycle += [k] * len(rows)
        run.prow += [x[0] for x in rows]
        run.psamp += [x[1] for x in rows]
        run.catchup.append(sum(x[2] for x in rows))
        tpc += beta * (com - tpc)
        if ncopy:
            crate += beta * (min(b, ncopy) / ncopy - crate)
        if upd:
            upd(st, act, b, com, ncopy)
        prev_full, prev_next = ncopy > 0 and b >= ncopy, j0 + com if j0 >= 0 else -2
        if r > 1:
            acc = 0.9 * acc + 0.1 * b / (r - 1)
        c += com
    return run


class _Offset:
    """Drafter array indexed by absolute position."""

    def __init__(self, arr, P):
        self.arr, self.P = arr, P

    def __getitem__(self, q):
        return self.arr[q - self.P]


def price(run, cost):
    """Per-cycle predicted ms: host + lookups + drafter passes + verify + sampling + rollback + index update."""
    a = run.arrays()
    L = a["pos"].astype(float)
    ms = cost.v(a["r"], L) + cost.overhead("host_per_cycle") + a["lookups"] * cost.overhead("lookup", L)
    ms = ms + cost.overhead("sample", a["r"])
    ms = ms + a["acc"] * cost.overhead("index_update_per_token")
    rej = a["r"] - a["acc"]
    ms = ms + np.where(rej > 0, cost.overhead("rollback", np.maximum(rej, 1)), 0.0)
    if run.prow:
        pc, pr = np.asarray(run.prow_cycle), np.asarray(run.prow, dtype=float)
        for dr in {d for d in run.drafter if d is not None}:
            sel = np.array([run.drafter[k] == dr for k in pc])
            if sel.any():
                np.add.at(ms, pc[sel], cost.d(dr[0], dr[1], pr[sel], L[pc[sel]]))
        np.add.at(ms, pc, cost.overhead("sample", np.asarray(run.psamp, dtype=float)))
    return ms


def plain_ms(run, cost):
    """Plain decoding of the same tokens: one 1-row step per token at its context."""
    return cost.plain(np.arange(run.P, run.P + run.N, dtype=float))


def pos_bin(i, edges=EDGES):
    return np.clip(np.searchsorted(edges, i, side="right") - 1, 0, len(edges) - 2)


def summary(run, cost, edges=EDGES):
    """Tokens, cycles, predicted time, speedup over plain, and the same per position bin of generated tokens."""
    ms = price(run, cost)
    pl = plain_ms(run, cost)
    a = run.arrays()
    nb = len(edges) - 1
    cb = pos_bin(a["pos"] - run.P, edges)
    t_bin = np.bincount(cb, weights=ms, minlength=nb)
    n_bin = np.bincount(cb, weights=a["acc"], minlength=nb)
    p_bin = np.bincount(pos_bin(np.arange(run.N), edges), weights=pl, minlength=nb)
    return {"id": run.id, "kind": run.kind, "tokens": int(a["acc"].sum()), "cycles": len(ms), "ms": float(ms.sum()),
            "plain_ms": float(pl.sum()), "speedup": float(pl.sum() / ms.sum()),
            "tokens_per_cycle": float(a["acc"].mean()), "rows_per_cycle": float(a["r"].mean()),
            "bins": [{"from": edges[k], "tokens": float(n_bin[k]), "ms": float(t_bin[k]),
                      "speedup": float(p_bin[k] / t_bin[k]) if t_bin[k] else None} for k in range(nb)]}


def fixed(act):
    """A policy that always returns `act`."""
    return lambda st: act

