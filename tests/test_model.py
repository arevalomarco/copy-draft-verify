import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "model"))
import costmodel  # noqa: E402
import policy as PL  # noqa: E402
import replay as R  # noqa: E402
from data import loops  # noqa: E402
from lookup import Lookup  # noqa: E402


def trace(prompt, tokens, draft=None, finished="eos"):
    return {"id": "t", "kind": "math", "split": "tuning", "prompt": list(prompt), "tokens": list(tokens),
            "draft": draft or {}, "finished": finished}


def test_copy_replay_matches_hand_computed_cycles():
    # c=4 no match; c=5 copies [2,3,4,1], 2 agree; c=8 no match; c=9 copies [2,3,5,1], 2 agree;
    # c=12 matches (1,2,3,4), copies [1,2,3,5], none agree
    run = R.replay(trace([1, 2, 3, 4], [1, 2, 3, 5, 1, 2, 3, 4, 9]), R.fixed(R.Action(m=4)))
    assert run.acc == [1, 3, 1, 3, 1]
    assert run.r == [1, 5, 1, 5, 5]
    assert run.pos == [4, 5, 8, 9, 12]


def _live_three(prompt, tokens, D, m, passes, maxt, n_tokens, seed):
    """h100/decoder.py three() with fake models: the target samples the trace on the true prefix; off it
    both models write a hash of the last tokens."""
    full = list(prompt) + list(tokens)
    P = len(prompt)
    rng = np.random.default_rng(seed)
    noise = {}

    def off(prefix):
        key = tuple(prefix[-3:]) + (len(prefix),)
        if key not in noise:
            noise[key] = int(rng.integers(0, 6))
        return noise[key]

    def tgt(prefix):
        return full[len(prefix)] if len(prefix) < len(full) and prefix == full[:len(prefix)] else off(prefix)

    def dft(prefix):
        q = len(prefix)
        return int(D[q - P]) if q < len(full) and prefix == full[:q] else off(prefix) + 100

    ctx = list(prompt)
    dvalid = len(ctx) - 1
    lk = Lookup(ctx, len(ctx))
    cycles = []
    while len(ctx) - P < n_tokens and len(ctx) < len(full):
        room = n_tokens - (len(ctx) - P) - 1
        lim = min(maxt, room)
        tent = []
        lk.advance(len(ctx))
        used, dv = 0, dvalid
        while used < passes and len(tent) < lim:
            cur = ctx + tent
            pos = len(cur)
            draft = []
            cap = lim - len(tent) - 1
            if m and cap > 0:
                lk.ctx = cur
                j, _ = lk.match(pos, 1)
                lk.ctx = ctx
                if j is not None:
                    draft = cur[j:min(j + m, len(ctx), j + cap)]
            seq = cur + draft
            toks = [dft(seq[:pos + i]) for i in range(len(draft) + 1)]
            a = 0
            while a < len(draft) and draft[a] == toks[a]:
                a += 1
            dv = pos + a
            tent += toks[:a + 1]
            used += 1
        pos = len(ctx)
        seq = ctx + tent
        toks = [tgt(seq[:pos + i]) for i in range(len(tent) + 1)]
        b = 0
        while b < len(tent) and tent[b] == toks[b]:
            b += 1
        dvalid = min(dv, pos + b)
        new = toks[:b + 1][:len(full) - pos]
        ctx += new
        cycles.append((pos, len(new), 1 + len(tent), b == len(tent)))
    assert ctx == full[:len(ctx)]
    return cycles


def test_three_level_replay_matches_live_decoder_loop():
    rng = np.random.default_rng(1)
    for seed in range(30):
        base = rng.integers(0, 6, 12).tolist()
        tokens = (base * 5)[:50]
        tokens = [t if rng.random() > 0.15 else int(rng.integers(0, 6)) for t in tokens]
        prompt = rng.integers(0, 6, 5).tolist()
        D = np.array([t if rng.random() < 0.7 else int(rng.integers(0, 6)) for t in tokens])
        m, passes, maxt = int(rng.integers(0, 6)), int(rng.integers(1, 4)), int(rng.integers(2, 10))
        cap = int(rng.integers(20, 60))
        live = _live_three(prompt, tokens, D, m, passes, maxt, cap, seed)
        tr = trace(prompt, tokens[:cap], {("x", 1): D[:cap]}, "cap" if cap < len(tokens) else "eos")
        run = R.replay(tr, R.fixed(R.Action(m=m, passes=passes, cap=maxt, drafter=("x", 1))), n_tokens=cap)
        assert [c[0] for c in live] == run.pos
        assert [c[1] for c in live] == run.acc
        for (_, _, r, clean), rr in zip(live, run.r):
            if clean:
                assert r == rr


def test_threshold_policy_beats_every_fixed_setting_on_renewal_data():
    rng = np.random.default_rng(0)
    M = 12
    for trial in range(50):
        S = 6
        w = rng.dirichlet(np.ones(S))
        p1, q = rng.uniform(0.05, 0.9, S), rng.uniform(0.2, 0.95, S)
        surv = p1[:, None] * q[:, None] ** np.arange(M)[None]
        X = 1 + np.concatenate([np.zeros((S, 1)), np.cumsum(surv, 1)], 1)
        rows = 1 + np.arange(M + 1)
        cost = 1 + rng.uniform(0, 0.15) * (rows - 1) + rng.uniform(0, 1) * (rows >= 9)
        C = np.broadcast_to(cost + rng.uniform(0, 0.3), (S, M + 1))
        lam, pol = PL.dinkelbach(X, C, w)
        for a in range(M + 1):
            assert lam >= w @ X[:, a] / (w @ C[:, a]) - 1e-12
        for _ in range(20):
            rnd = rng.integers(0, M + 1, S)
            assert lam >= w @ X[np.arange(S), rnd] / (w @ C[np.arange(S), rnd]) - 1e-12


def test_geometric_closed_form_matches_argmax_under_linear_cost():
    for p1 in (0.2, 0.5, 0.9):
        for q in (0.3, 0.6, 0.9):
            for lamd in (0.01, 0.1, 0.3, 0.6):
                obj = [sum(p1 * q ** (k - 1) for k in range(1, m + 1)) - lamd * m for m in range(17)]
                assert PL.geometric_m(p1, q, 1.0, lamd, 16) == int(np.argmax(obj))


def test_fit_recovers_known_coefficients_and_step():
    a, b, c, e, s9, u9 = 20.0, 0.4, 1.1, 0.45, 12.0, 2.0
    cells = []
    for L in (512, 1024, 2048, 4096, 8192, 16384, 32768):
        for r in (1, 2, 3, 4, 6, 8, 12, 16, 24, 32):
            x = L / 1000
            cells.append({"r": r, "L": L, "ms": a + b * r + c * x + e * r * x + (r >= 9) * (s9 + u9 * x)})
    cm = costmodel.Cost({"verify": cells})
    rep = cm.report["verify"]
    assert rep["steps"] == [9]  # placed right after the last measured count below the jump
    assert rep["cv_rms"] < 1e-6
    got = rep["form"]
    for k, x in (("a", a), ("b", b), ("c/1K", c), ("e/1K", e), ("s9", s9), ("u9/1K", u9)):
        assert abs(got[k] - x) < 1e-3, (k, got[k], x)
    assert abs(cm.v(16, 5000) - (a + b * 16 + c * 5 + e * 80 + s9 + u9 * 5)) < 1e-6
    tab = costmodel.Cost({"verify": cells}, mode="table")
    assert abs(tab.v(4, 4096) - cells[3 * 10 + 3]["ms"]) < 1e-9
    ceil = costmodel.Cost({"verify": cells}, mode="table_ceil")
    assert abs(ceil.v(9, 4096) - cells[3 * 10 + 6]["ms"]) < 1e-9 and abs(ceil.v(8, 4096) - cells[3 * 10 + 5]["ms"]) < 1e-9
    moved = costmodel.Cost({"verify": cells}, mode="table", host_offset=0.5)
    assert abs(moved.v(4, 4096) - tab.v(4, 4096) - 0.5) < 1e-9 and abs(moved.plain(4096) - tab.plain(4096) - 0.5) < 1e-9


def test_loop_detector_marks_repeats_after_the_first_period():
    t = list(range(100, 120)) + [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11] * 4 + list(range(200, 220))
    off, cau = loops(t)
    assert not off[:31].any() and off[31:64].all() and not off[64:].any()
    assert cau[53] and not cau[52]


def test_oracle_proposes_only_surviving_copies():
    tr = trace([1, 2, 3, 4], [1, 2, 3, 5, 1, 2, 3, 4, 9, 1, 2, 3, 5, 1, 2])
    cells = [{"r": r, "L": L, "ms": 10 + 0.1 * r} for r in (1, 2, 4, 8, 17) for L in (1, 100)]
    cm = costmodel.Cost({"verify": cells}, mode="table")
    run = R.replay(tr, PL.Oracle(tr, [1.0] * 5, cm))
    assert all(acc == n + 1 or c + acc == run.P + run.N for acc, n, c in zip(run.acc, run.n_copy, run.pos))


def test_table_policy_reads_cells_like_the_decoders():
    import compile as CP

    table = [[[[gb, 1 if lb else 0, max(7, gb)] for _ in range(4)] for gb in range(9)] for lb in range(5)]
    pol = PL.TablePolicy(CP.spec_of(table, "m3pro", ("L10", 1024), "t", "tuning"))
    st = R.State(L=3000, gen=2900, g=5, loop=False, tok_per_cycle=2, copy_rate=0.3, dist=10, nd=1, prev_full=False,
                 same_src=False, acc=0.55)
    assert pol.cell(st) == (1, 4, 2)
    assert pol(st) == R.Action(m=4, passes=1, cap=7, drafter=("L10", 1024))


def test_monotone_choice_keeps_copy_length_nondecreasing_in_match_length():
    import compile as CP

    acts = [R.Action(m=m) for m in (1, 3, 7)]
    rng = np.random.default_rng(0)
    cells = {(lb, gb, ab): (int(rng.integers(0, 50)), rng.uniform(1, 4, 3), rng.uniform(1, 2, 3))
             for lb in range(5) for gb in range(9) for ab in range(4)}
    table = CP.choose(cells, acts, np.ones(5))
    for lb in range(5):
        for ab in range(4):
            ms = [table[lb][gb][ab].m for gb in range(1, 9)]
            assert ms == sorted(ms)
    import itertools

    for lb, ab in ((0, 0), (3, 2)):
        val = [cells[(lb, gb, ab)] for gb in range(1, 9)]
        score = [max(n, 1) * (X - C) for n, X, C in val]
        brute = max(sum(score[g][c[g]] for g in range(8)) for c in itertools.product(range(3), repeat=8)
                    if list(c) == sorted(c))
        got = sum(score[gb - 1][acts.index(table[lb][gb][ab])] for gb in range(1, 9))
        assert abs(got - brute) < 1e-9


def test_margin_stop_ends_drafting_after_a_low_margin_token():
    toks = list(range(10, 30))
    tr = trace([1, 2, 3], toks, {("x", 1): np.array(toks)})
    tr["dmargin"] = {("x", 1): np.array([5.0, 0.1] + [5.0] * 18)}
    run = R.replay(tr, R.fixed(R.Action(m=0, passes=1, cap=8, drafter=("x", 1), theta=0.5, max_passes=3)))
    assert run.acc[0] == 3 and run.passes[0] == 2
    run = R.replay(tr, R.fixed(R.Action(m=0, passes=1, cap=8, drafter=("x", 1), theta=0.0, max_passes=5)))
    assert run.acc[0] == 6 and run.passes[0] == 5  # confident stretch: drafts up to max_passes
    run = R.replay(tr, R.fixed(R.Action(m=0, passes=3, cap=8, drafter=("x", 1))))
    assert run.acc[0] == 4 and run.passes[0] == 3


def test_catchup_rows_match_the_h100_decoder():
    import re

    src = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "h100", "decoder.py")).read()
    assert int(re.search(r"^CATCHUP = (\d+)", src, re.M).group(1)) == R.H100_CATCHUP


def test_drafter_arrays_are_taken_from_the_true_drafter_under_the_priced_key():
    import heldout as H

    own, other = np.array([5, 6]), np.array([7, 8])
    src = {"draft": {("L10lc", 1024): own, ("L10", 1024): other}, "dmargin": {}}
    t = {"draft": {}, "dmargin": {}}
    assert H.put_drafts(t, src, ("L10lc", 1024), ("L10", 1024), R.fixed(R.Action(m=7)))
    assert t["draft"] == {("L10", 1024): own}
    assert not H.put_drafts(t, {"draft": {("L10", 1024): other}, "dmargin": {}}, ("L10lc", 1024), ("L10", 1024), None)


def test_paired_stats_t_quantile_and_sign_test_match_tables():
    import heldout as H

    assert abs(H.t_quantile(0.975, 20) - 2.086) < 1e-3
    st = H.paired_stats([1.05] * 18 + [0.98] * 3, ["math"] * 10 + ["code"] * 11)
    assert st["ahead"] == 18 and abs(st["sign_p"] - 0.00149) < 1e-5
    assert st["t_lo"] < st["geomean"] < st["t_hi"]


def test_upper_estimates_cover_zero_and_the_best_table_found():
    import glob
    import json

    files = glob.glob(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "model", "out", "prelim", "upper_*.json"))
    for f in files:
        rep = json.load(open(f))
        found = max([c["geomean"] for k, c in rep["tables"].items() if not k.startswith("mg_")] + [1.0]) - 1
        for name in ("per_state", "cells"):
            assert rep["upper_over_best_fixed"][name] >= max(0.0, found), (f, name)
