"""Rate-optimal policies (the theory section of the report) fitted on tuning traces, and the best fixed setting as the baseline.

Cycles are renewal epochs; the long-run rate is E[tokens] / E[cost]. By Dinkelbach the optimal stationary
policy maximizes, per cycle, E[tokens | s, a] - lambda* E[cost | s, a], with lambda* the optimal rate; L drifts
slowly, so lambda* is solved per position bin (the local optimal rate). Two policies:

  CopyThreshold  copy drafts: m*(g, bin; L) = argmax_m sum_{k <= m} q_k(g, bin) - lambda*(bin) v(1 + m, L),
                 which is the threshold rule "propose copy k iff q_k >= lambda* (v(1 + k, L) - v(k, L))" when
                 q_k falls and v is convex in r (rule="while" applies the threshold literally).
  PlugIn         any action grid (copy length, drafter passes, cap, drafter): argmax_a Xbar(s, a) -
                 lambda*(bin) Cbar(s, a), with Xbar, Cbar estimated by running every action for one cycle
                 at the cycle starts the current policy visits (state s = match-length class x bin).

Both iterate policy -> replay on tuning -> (survival on visited starts, lambda* per bin) -> policy, the
Dinkelbach update. Only tuning traces enter the fit.
"""

import numpy as np
import replay as R
from data import features
from stats import EDGES, GM, pos_bin

MMAX = 16
SHRINK = 50.0  # pseudo-count pulling a sparse (bin, g) cell's survival toward the pooled one
G_CLASS = (0, 1, 2, 3, 4, 4, 6, 6, 8)  # match length -> class for PlugIn states (merges sparse lengths)


def dinkelbach(X, C, w, tol=1e-12, iters=100):
    """Exact optimum over deterministic stationary policies for i.i.d. cycle states: X[s, a], C[s, a] expected
    tokens and cost, w[s] state probabilities. Returns (lambda*, policy[s])."""
    X, C, w = (np.asarray(x, dtype=float) for x in (X, C, w))
    pol = np.zeros(len(w), dtype=int)
    lam = float(w @ X[:, 0] / (w @ C[:, 0]))
    for _ in range(iters):
        pol = np.argmax(X - lam * C, axis=1)
        s = np.arange(len(w))
        new = float(w @ X[s, pol] / (w @ C[s, pol]))
        if abs(new - lam) <= tol:
            return new, pol
        lam = new
    return lam, pol


def geometric_m(p1, q, lam, delta, mmax=MMAX):
    """Closed form for q_k = p1 q^(k-1) and constant marginal row cost delta: the largest m with
    p1 q^(m-1) >= lam delta, i.e. 1 + floor(ln(lam delta / p1) / ln q), or 0 if p1 < lam delta."""
    if p1 < lam * delta:
        return 0
    if q <= 0:
        return 1
    if q >= 1 or lam * delta <= 0:
        return mmax
    return int(min(mmax, 1 + np.floor(np.log(lam * delta / p1) / np.log(q) + 1e-12)))


def speeds(trs, policy, cost, **kw):
    return [R.summary(R.replay(t, policy, **kw), cost) for t in trs]


def ratio_ci(sa, sb, seed=0, n_boot=2000):
    """Geometric-mean ratio of paired per-problem speedups, bootstrap 95% interval, problems ahead, per problem."""
    x = np.log([a["speedup"] / b["speedup"] for a, b in zip(sa, sb)])
    rng = np.random.default_rng(seed)
    bs = [np.mean(x[rng.integers(0, len(x), len(x))]) for _ in range(n_boot)]
    return {"geomean": float(np.exp(x.mean())), "lo": float(np.exp(np.percentile(bs, 2.5))),
            "hi": float(np.exp(np.percentile(bs, 97.5))), "ahead": int((x > 0).sum()), "n": len(x),
            "per_problem": {a["id"]: round(float(np.exp(v)), 4) for a, v in zip(sa, x)}}


def geomean(x):
    return float(np.exp(np.mean(np.log(x))))


def best_fixed(trs, cost, actions):
    """The fixed action with the highest geometric-mean predicted speedup over plain on `trs`."""
    res = {a: geomean([s["speedup"] for s in speeds(trs, R.fixed(a), cost)]) for a in actions}
    best = max(res, key=res.get)
    return best, res


def bin_rates(sums, nb):
    """lambda per bin = tokens / ms pooled over traces; empty bins take the last nonempty one."""
    tok, ms = np.zeros(nb), np.zeros(nb)
    for s in sums:
        for k, b in enumerate(s["bins"][:nb]):
            tok[k] += b["tokens"]
            ms[k] += b["ms"]
    lam = np.where(ms > 0, tok / np.maximum(ms, 1e-9), np.nan)
    for k in range(nb):
        if np.isnan(lam[k]):
            lam[k] = lam[k - 1] if k else np.nanmean(lam)
    return lam


class CopyThreshold:
    def __init__(self, q, lam, cost, edges=EDGES, rule="argmax", mmax=MMAX):
        self.q, self.lam, self.cost, self.edges, self.rule, self.mmax = q, lam, cost, edges, rule, mmax
        self._cache = {}

    def table(self, b, L):
        """m*[g] for bin b at context L (cached per 256 tokens of context)."""
        key = (b, int(L) // 256)
        if key not in self._cache:
            Lc = (int(L) // 256) * 256 + 128
            v = self.cost.v(np.arange(1, self.mmax + 2), np.full(self.mmax + 1, float(Lc)))
            lam = self.lam[b]
            ms = [0] * (GM + 1)
            for g in range(1, GM + 1):
                q = self.q[b, g, :self.mmax]
                if self.rule == "while":
                    m = 0
                    while m < self.mmax and q[m] >= lam * (v[m + 1] - v[m]):
                        m += 1
                else:
                    obj = np.concatenate([[0.0], np.cumsum(q)]) - lam * v
                    m = int(np.argmax(obj))
                ms[g] = m
            self._cache[key] = tuple(ms)
        return self._cache[key]

    def __call__(self, st):
        b = int(pos_bin(st.gen, self.edges))
        return R.Action(m=self.table(b, st.L))


def visited_survival(trs, runs, edges=EDGES, k=MMAX):
    """q[bin, g, k] = P(A >= k | g, bin) on the cycle starts of `runs`, shrunk toward the pooled-over-bins value."""
    nb = len(edges) - 1
    n = np.zeros((nb, GM + 1))
    s = np.zeros((nb, GM + 1, k))
    for t, run in zip(trs, runs):
        f = features(t)
        i = np.asarray(run.pos) - run.P
        G, A, b = f["G"][i], f["A"][i], pos_bin(i, edges)
        np.add.at(n, (b, G), 1)
        for kk in range(k):
            sel = A >= kk + 1
            np.add.at(s[..., kk], (b[sel], G[sel]), 1)
    pooled = s.sum(0) / np.maximum(n.sum(0), 1)[:, None]
    q = (s + SHRINK * pooled[None]) / (n[..., None] + SHRINK)
    return np.minimum.accumulate(q, axis=-1), n


def fit_copy(trs, cost, start, edges=EDGES, iters=6, rule="argmax", mmax=MMAX):
    """Dinkelbach iteration for CopyThreshold from the fixed action `start`. Returns the policy and a log."""
    pol = R.fixed(start)
    log = []
    nb = len(edges) - 1
    for it in range(iters):
        runs = [R.replay(t, pol) for t in trs]
        sums = [R.summary(r, cost) for r in runs]
        lam = bin_rates(sums, nb)
        q, n = visited_survival(trs, runs, edges, mmax)
        log.append({"iter": it, "geomean_speedup": geomean([s["speedup"] for s in sums]), "lambda_tok_per_ms": lam.round(5).tolist()})
        pol = CopyThreshold(q, lam, cost, edges, rule, mmax)
    sums = speeds(trs, pol, cost)
    log.append({"iter": iters, "geomean_speedup": geomean([s["speedup"] for s in sums])})
    return pol, log


class PlugIn:
    def __init__(self, table, lam, edges=EDGES):
        self.table, self.lam, self.edges = table, lam, edges  # table[(bin, gclass)] -> (actions, X, C)

    def __call__(self, st):
        b = int(pos_bin(st.gen, self.edges))
        acts, X, C = self.table[(b, G_CLASS[st.g])]
        return acts[int(np.argmax(X - self.lam[b] * C))]


def _all_actions(t, lk, c, actions, fake, err_keep=0, dvalid=None, catchup=0):
    """Append one cycle from c under every action to `fake` (a Run used only for pricing). dvalid: the drafter's
    processed prefix at c (default c - 1, the state after a rejection)."""
    full = t["prompt"] + t["tokens"] if "_full" not in t else t["_full"]
    t["_full"] = full
    P, end = len(t["prompt"]), len(full)
    room = (1 << 30) if t.get("finished") != "cap" else end - c - 1
    for act in actions:
        D = R._Offset(t["draft"][act.drafter], P) if act.passes else None
        M = R._Offset(t["dmargin"][act.drafter], P) if (act.theta is not None or act.theta_copy is not None) else None
        b, rows, r, _, _, _, nlook, _ = R.cycle(full, end, D, lk, c, c - 1 if dvalid is None else dvalid, act, room, err_keep,
                                                catchup, M)
        k = len(fake.pos)
        fake.pos.append(c)
        fake.r.append(r)
        fake.acc.append(min(b + 1, end - c))
        fake.lookups.append(nlook)
        fake.drafter.append(act.drafter)
        for x in ("g", "n_copy", "kept", "passes"):
            getattr(fake, x).append(0)
        fake.prow_cycle += [k] * len(rows)
        fake.prow += [x[0] for x in rows]
        fake.psamp += [x[1] for x in rows]


def counterfactual(trs, runs, cost, actions, edges=EDGES, stride=1, err_keep=0):
    """For every visited cycle start (every `stride`-th), run each action for one cycle: mean tokens and ms per
    (bin, gclass, action). The drafter head is taken as 1 token (the case after a rejection)."""
    nb = len(edges) - 1
    keys = [(b, gc) for b in range(nb) for gc in sorted(set(G_CLASS))]
    X = {k: np.zeros(len(actions)) for k in keys}
    C = {k: np.zeros(len(actions)) for k in keys}
    n = {k: 0 for k in keys}
    for t, run in zip(trs, runs):
        P = len(t["prompt"])
        f = features(t)
        lk = R.Lookup(t["prompt"] + t["tokens"], P)
        fake = R.Run(t["id"], t["kind"], P, len(t["tokens"]))
        owner = []
        for c in run.pos[::stride]:
            i = c - P
            _all_actions(t, lk, c, actions, fake, err_keep)
            key = (int(pos_bin(i, edges)), G_CLASS[int(f["G"][i])])
            owner += [(key, ai) for ai in range(len(actions))]
            n[key] += 1
        ms = R.price(fake, cost)
        for (key, ai), x, y in zip(owner, fake.acc, ms):
            X[key][ai] += x
            C[key][ai] += y
    return {k: (actions, X[k] / max(n[k], 1), C[k] / max(n[k], 1)) for k in keys if n[k]}, n


class OracleAll:
    """Headroom for any action grid on one trace: at each cycle start runs every action for one cycle on the
    trace and takes the best realized tokens - lambda(bin) ms. Knows each cycle's outcome; no policy on observable
    state can do better cycle by cycle."""

    def __init__(self, tr, actions, lam, cost, edges=EDGES):
        self.t, self.actions, self.lam, self.cost, self.edges = tr, actions, lam, cost, edges
        self.lk = R.Lookup(tr["prompt"] + tr["tokens"], len(tr["prompt"]))

    def __call__(self, st):
        fake = R.Run("", "", len(self.t["prompt"]), len(self.t["tokens"]))
        _all_actions(self.t, self.lk, st.L, self.actions, fake)
        ms = R.price(fake, self.cost)
        b = int(pos_bin(st.gen, self.edges))
        return self.actions[int(np.argmax(np.asarray(fake.acc) - self.lam[b] * ms))]


def fit_oracle_all(trs, cost, actions, lam0, edges=EDGES, iters=2):
    lam = np.asarray(lam0, dtype=float)
    for _ in range(iters):
        sums = [R.summary(R.replay(t, OracleAll(t, actions, lam, cost, edges)), cost) for t in trs]
        lam = bin_rates(sums, len(edges) - 1)
    return [R.summary(R.replay(t, OracleAll(t, actions, lam, cost, edges)), cost) for t in trs], lam


def fit_plugin(trs, cost, actions, start, edges=EDGES, iters=4, stride=1):
    """Dinkelbach iteration for PlugIn over `actions`, starting from the fixed action `start`."""
    pol = R.fixed(start)
    log = []
    nb = len(edges) - 1
    full_table = None
    for it in range(iters):
        runs = [R.replay(t, pol) for t in trs]
        sums = [R.summary(r, cost) for r in runs]
        lam = bin_rates(sums, nb)
        log.append({"iter": it, "geomean_speedup": geomean([s["speedup"] for s in sums]), "lambda_tok_per_ms": lam.round(5).tolist()})
        table, _ = counterfactual(trs, runs, cost, actions, edges, stride)
        if full_table is None:
            full_table = table
        full_table = {**full_table, **table}
        pol = PlugIn(full_table, lam, edges)
    sums = speeds(trs, pol, cost)
    log.append({"iter": iters, "geomean_speedup": geomean([s["speedup"] for s in sums])})
    return pol, log


def paired(trs, pol_a, pol_b, cost, n_boot=2000, seed=0):
    """Per problem speed ratio a / b: geometric mean and 95% bootstrap interval over problems."""
    ra = speeds(trs, pol_a, cost)
    rb = speeds(trs, pol_b, cost)
    x = np.log([a["speedup"] / b["speedup"] for a, b in zip(ra, rb)])
    rng = np.random.default_rng(seed)
    bs = [np.exp(np.mean(x[rng.integers(0, len(x), len(x))])) for _ in range(n_boot)]
    return {"geomean": float(np.exp(x.mean())), "lo": float(np.percentile(bs, 2.5)), "hi": float(np.percentile(bs, 97.5)),
            "ahead": int((x > 0).sum()), "n": len(x), "per_problem": {a["id"]: float(np.exp(v)) for a, v in zip(ra, x)},
            "a": ra, "b": rb}


class Oracle:
    """Copy-only headroom on one trace: knows the true agreement A at every cycle start and proposes the k <= A
    (all survive) that maximizes 1 + k - lambda(bin) v(1 + k, L). No predictor of survival can do better."""

    def __init__(self, tr, lam, cost, edges=EDGES, mmax=MMAX):
        f = features(tr)
        self.A, self.J, self.P = f["A"], f["J"], len(tr["prompt"])
        self.lam, self.cost, self.edges, self.mmax = lam, cost, edges, mmax
        self._v = {}

    def __call__(self, st):
        if not st.g:
            return R.Action(m=0)
        b = int(pos_bin(st.gen, self.edges))
        key = int(st.L) // 256
        if key not in self._v:
            self._v[key] = self.cost.v(np.arange(1, self.mmax + 2), np.full(self.mmax + 1, key * 256.0 + 128))
        a = min(int(self.A[st.gen]), self.mmax, st.dist)
        k = np.arange(a + 1)
        return R.Action(m=int(np.argmax(1 + k - self.lam[b] * self._v[key][k])))


def fit_oracle(trs, cost, lam0, edges=EDGES, iters=3, mmax=MMAX):
    """Oracle runs with lambda per bin iterated to the oracle's own rate (Dinkelbach)."""
    lam = np.asarray(lam0, dtype=float)
    for _ in range(iters):
        sums = [R.summary(R.replay(t, Oracle(t, lam, cost, edges, mmax)), cost) for t in trs]
        lam = bin_rates(sums, len(edges) - 1)
    return [R.summary(R.replay(t, Oracle(t, lam, cost, edges, mmax)), cost) for t in trs], lam


KB = (1, 2, 3, 4, 6, 9)  # k buckets start at these k


def _state_x(st):
    return np.array([np.log(max(st.nd, 1)), float(st.nd == 1), np.log1p(st.dist) / 5, float(st.prev_full),
                     float(st.same_src), float(st.prev_full and st.same_src), st.copy_rate, st.tok_per_cycle / 4,
                     np.log1p(st.gen) / 10])


NS = 9


def _rows(st, ks):
    """Design rows (one per k) for the hazard P(A >= k | A >= k - 1, state)."""
    s = _state_x(st)
    X = np.zeros((len(ks), GM + len(KB) + GM + 2 * NS))
    for r, k in enumerate(ks):
        X[r, st.g - 1] = 1
        X[r, GM + np.searchsorted(KB, k, side="right") - 1] = 1
        if k == 1:
            X[r, GM + len(KB) + st.g - 1] = 1
            X[r, 2 * GM + len(KB) + NS:] = s
        X[r, 2 * GM + len(KB):2 * GM + len(KB) + NS] = s
    return X


def hazard_data(trs, runs, kmax=MMAX):
    """Hazard rows from the visited cycle starts with a hit: y = 1 if the k-th copied token is right given the
    first k - 1 were. Also returns per-start (state, A, problem index) for calibration."""
    Xs, ys, starts = [], [], []
    for pi, (t, run) in enumerate(zip(trs, runs)):
        A = features(t)["A"]
        for st in run.states:
            if not st.g:
                continue
            a = int(A[st.gen])
            ks = list(range(1, min(a + 1, kmax, st.dist) + 1))
            Xs.append(_rows(st, ks))
            ys.append((np.array(ks) <= a).astype(float))
            starts.append((st, a, pi))
    return np.concatenate(Xs), np.concatenate(ys), starts


def fit_logistic(X, y, ridge=1e-2, iters=25):
    w = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ w))
        g = X.T @ (p - y) + ridge * w
        H = (X * (p * (1 - p))[:, None]).T @ X + ridge * np.eye(len(w))
        step = np.linalg.solve(H, g)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return w


class Hazard:
    """Survival q_k(state) = prod_{i <= k} sigmoid(x(state, i) . w)."""

    def __init__(self, w, kmax=MMAX):
        self.w, self.kmax = w, kmax

    def surv(self, st):
        return np.cumprod(1 / (1 + np.exp(-_rows(st, range(1, self.kmax + 1)) @ self.w)))


class CopyModel(CopyThreshold):
    """CopyThreshold with survival from a fitted Hazard instead of the (g, bin) table."""

    def __init__(self, hz, lam, cost, edges=EDGES, mmax=MMAX):
        super().__init__(None, lam, cost, edges, "argmax", mmax)
        self.hz = hz

    def __call__(self, st):
        if not st.g:
            return R.Action(m=0)
        b = int(pos_bin(st.gen, self.edges))
        key = int(st.L) // 256
        if key not in self._cache:
            self._cache[key] = self.cost.v(np.arange(1, self.mmax + 2), np.full(self.mmax + 1, key * 256.0 + 128))
        q = self.hz.surv(st)[:min(self.mmax, st.dist)]
        obj = np.concatenate([[0.0], np.cumsum(q)]) - self.lam[b] * self._cache[key][:len(q) + 1]
        return R.Action(m=int(np.argmax(obj)))


def fit_copy_model(trs, cost, base_pol, edges=EDGES, iters=3, mmax=MMAX):
    """Hazard fitted on the cycle starts the match-length policy visits, then Dinkelbach on lambda per bin."""
    runs = [R.replay(t, base_pol) for t in trs]
    X, y, _ = hazard_data(trs, runs, mmax)
    hz = Hazard(fit_logistic(X, y), mmax)
    lam = base_pol.lam
    log = []
    for it in range(iters):
        pol = CopyModel(hz, lam, cost, edges, mmax)
        sums = speeds(trs, pol, cost)
        log.append({"iter": it, "geomean_speedup": geomean([s["speedup"] for s in sums])})
        lam = bin_rates(sums, len(edges) - 1)
    return CopyModel(hz, lam, cost, edges, mmax), hz, log


def bin_ratio(sa, sb, nb):
    """Per position bin, pooled speed of a over pooled speed of b (tokens / ms summed over problems)."""
    out = []
    for k in range(nb):
        ta = sum(s["bins"][k]["tokens"] for s in sa if len(s["bins"]) > k)
        ma = sum(s["bins"][k]["ms"] for s in sa if len(s["bins"]) > k)
        tb = sum(s["bins"][k]["tokens"] for s in sb if len(s["bins"]) > k)
        mb = sum(s["bins"][k]["ms"] for s in sb if len(s["bins"]) > k)
        out.append(float((ta / ma) / (tb / mb)) if ma and mb else None)
    return out


def check_policy(spec):
    """The load-time rules of h100/decoder.py check_policy: reject a file the decoders and replay would read differently."""
    cells = [c for t in spec["table"] for row in t for c in row]
    nL = len(spec["L_edges"]) + 1
    assert len(spec["table"]) == nL and all(len(t) == len(spec["g_edges"]) + 1 for t in spec["table"]), spec["id"]
    assert all(len(row) == len(spec["acc_edges"]) + 1 for t in spec["table"] for row in t), spec["id"]
    assert all(t >= n for n, p, t in cells if p == 0), (spec["id"], "a copy-only cell needs maxt >= n_copy")
    if "margin_stop" in spec:
        assert len(spec["margin_stop"]) == nL and spec["max_passes"] >= max(p for _, p, _ in cells), spec["id"]
    if "margin_copy" in spec:
        assert "margin_stop" in spec and spec["margin_copy"] is not None and len(spec["margin_copy"]) == nL, spec["id"]
    return spec


class TablePolicy:
    """Executes a FORMATS.md section 4 policy file exactly as the decoders do: cell from (L, g, acc) bins
    (np.searchsorted side="right"), action (n_copy, passes, maxt) with the file's drafter."""

    def __init__(self, spec):
        self.spec = check_policy(spec)
        self.Le, self.ge, self.ae = (np.asarray(spec[k], dtype=float) for k in ("L_edges", "g_edges", "acc_edges"))
        self.dr = (spec.get("drafter"), spec.get("W"))

    def cell(self, st):
        return (int(np.searchsorted(self.Le, st.L, side="right")), int(np.searchsorted(self.ge, st.g, side="right")),
                int(np.searchsorted(self.ae, st.acc, side="right")))

    def __call__(self, st):
        lb, gb, ab = self.cell(st)
        n, p, t = self.spec["table"][lb][gb][ab]
        if not p:
            return R.Action(m=n, passes=0, cap=t)
        if "margin_stop" not in self.spec:
            return R.Action(m=n, passes=p, cap=t, drafter=self.dr)
        tc = self.spec["margin_copy"][lb] if "margin_copy" in self.spec else None
        return R.Action(m=n, passes=p, cap=t, drafter=self.dr, theta=self.spec["margin_stop"][lb],
                        max_passes=self.spec["max_passes"], theta_copy=tc)
