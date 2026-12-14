"""Pass costs from a cost file (docs/FORMATS.md section 2): exact table with interpolation, or a fitted form.

Fitted form, per pass kind (verify; each drafter name x W), in ms:

    t(r, L) = a + b r + c L + e r L + sum_{t in steps} [r >= t] (s_t + u_t L)

a: weights and launches; b: per-row compute; c: cache read; e: per-row attention; steps: kernel switches
(MLX's verify kernel jumps at 9 rows). Steps are chosen by held-out cells (k-fold over grid cells, relative
error), so a step enters only if it predicts cells it was not fitted on. A drafter whose file has one L uses
t(r) = a + b r (+ steps).

  uv run --with numpy python model/costmodel.py mlx/out/superrun/cost_m3pro.json
"""

import argparse
import json
from itertools import combinations

import numpy as np

KFOLD = 5


def _interp_lin(x, xs, ys):
    """np.interp with linear extrapolation past both ends (costs keep growing past the grid)."""
    x = np.asarray(x, dtype=float)
    xs, ys = np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)
    if len(xs) == 1:
        return np.full_like(x, ys[0])
    y = np.interp(x, xs, ys)
    lo, hi = x < xs[0], x > xs[-1]
    y = np.where(lo, ys[0] + (x - xs[0]) * (ys[1] - ys[0]) / (xs[1] - xs[0]), y)
    return np.where(hi, ys[-1] + (x - xs[-1]) * (ys[-1] - ys[-2]) / (xs[-1] - xs[-2]), y)


class Table:
    """Exact cell values; in r linear between measured rows, or with ceil=True the value of the next measured
    row count (kernels switch right after a measured count, so linear would price r = 9 between 8 and 12);
    then linear in L."""

    def __init__(self, cells, ceil=False):
        self.Ls = sorted({L for _, L, _ in cells})
        self.rows = {L: sorted((r, ms) for r, L2, ms in cells if L2 == L) for L in self.Ls}
        self.ceil = ceil

    def _in_r(self, r, l):
        """Past the largest measured r both modes extrapolate linearly (a long drafter catch-up pass)."""
        xs, ys = (np.array(v, dtype=float) for v in zip(*self.rows[l]))
        if self.ceil:
            inside = ys[np.clip(np.searchsorted(xs, np.ceil(r - 1e-9)), 0, len(xs) - 1)]
        else:
            inside = np.interp(r, xs, ys)
        return np.where(r > xs[-1], _interp_lin(r, xs, ys), inside) if len(xs) > 1 else inside

    def __call__(self, r, L):
        r, L = np.broadcast_arrays(np.asarray(r, dtype=float), np.asarray(L, dtype=float))
        shape = r.shape
        r, L = r.ravel(), L.ravel()
        per_L = np.array([self._in_r(r, l) for l in self.Ls])
        if len(self.Ls) == 1:
            return per_L[0].reshape(shape)
        Ls = np.array(self.Ls, dtype=float)
        i = np.clip(np.searchsorted(Ls, L) - 1, 0, len(Ls) - 2)
        w = (L - Ls[i]) / (Ls[i + 1] - Ls[i])
        n = np.arange(len(r))
        lo, hi = per_L[i, n], per_L[i + 1, n]
        return (lo + w * (hi - lo)).reshape(shape)


def _features(r, L, steps, use_L):
    r, L = np.broadcast_arrays(np.asarray(r, dtype=float), np.asarray(L, dtype=float) / 1000.0)
    cols = [np.ones_like(r), r] + ([L, r * L] if use_L else [])
    for t in steps:
        s = (r >= t).astype(float)
        cols += [s] + ([s * L] if use_L else [])
    return np.stack(cols, axis=-1)


class Fit:
    """Least squares on relative error for a fixed set of step thresholds."""

    def __init__(self, cells, steps=(), use_L=True):
        self.steps, self.use_L = tuple(steps), use_L
        r, L, y = (np.array(x, dtype=float) for x in zip(*cells))
        X = _features(r, L, self.steps, use_L) / y[:, None]
        self.coef, *_ = np.linalg.lstsq(X, np.ones_like(y), rcond=None)

    def __call__(self, r, L):
        return _features(r, L, self.steps, self.use_L) @ self.coef

    def describe(self):
        names = ["a", "b"] + (["c/1K", "e/1K"] if self.use_L else [])
        for t in self.steps:
            names += [f"s{t}"] + ([f"u{t}/1K"] if self.use_L else [])
        return dict(zip(names, (round(float(c), 5) for c in self.coef)))


def _rel(pred, y):
    return (np.asarray(pred) - np.asarray(y)) / np.asarray(y)


def cv_error(cells, make, k=KFOLD, seed=0):
    """Relative errors of each cell predicted by a model fitted without its fold."""
    idx = np.random.default_rng(seed).permutation(len(cells))
    err = np.zeros(len(cells))
    for f in range(k):
        test = idx[f::k]
        train = [cells[i] for i in idx if i not in set(test)]
        model = make(train)
        for i in test:
            err[i] = _rel(model(cells[i][0], cells[i][1]), cells[i][2])
    return err


def select(cells, max_steps=3):
    """The form with the lowest held-out rms relative error; candidates: no step, or 1..max_steps steps, each
    placed right after a measured row count (the conservative reading of a jump between two measured counts)."""
    use_L = len({L for _, L, _ in cells}) > 1
    rs = sorted({r for r, _, _ in cells})
    n_par = 4 if use_L else 2
    cands = [()]
    for n in range(1, max_steps + 1):
        cands += [c for c in combinations([x + 1 for x in rs[:-1]], n)]
    best = None
    for steps in cands:
        if len(cells) - len(cells) // KFOLD <= n_par * (1 + len(steps)):
            continue
        e = cv_error(cells, lambda tr, s=steps: Fit(tr, s, use_L))
        rms = float(np.sqrt(np.mean(e ** 2)))
        if best is None or rms < best[0] - 1e-4:  # a step must buy real held-out accuracy
            best = (rms, steps)
    fit = Fit(cells, best[1], use_L)
    table_cv = cv_error(cells, Table) if len(cells) > KFOLD else np.zeros(len(cells))
    return fit, {"form": fit.describe(), "steps": list(best[1]), "cv_rms": best[0],
                 "table_cv_rms": float(np.sqrt(np.mean(table_cv ** 2))),
                 "cells": [{"r": r, "L": L, "ms": y, "fit_rel_err": float(_rel(fit(r, L), y))} for r, L, y in cells]}


class Cost:
    """v(r, L), d(name, W, r, L), plain(L), overheads in ms, all vectorized over r and L.
    mode 'table' uses the measured cells (linear in r), 'table_ceil' the next measured row count's cost, 'fit'
    the selected fitted form."""

    def __init__(self, src, mode="fit", host_offset=0.0):
        self.raw = json.load(open(src)) if isinstance(src, str) else src
        self.mode = mode
        # ms added per pass on another node: one number for every pass, or {"v": .., "d": .., "plain": ..}
        self.off = host_offset if isinstance(host_offset, dict) else {"v": host_offset, "d": host_offset, "plain": host_offset}
        self.report = {}
        self._v = self._model("verify", [(c["r"], c["L"], c["ms"]) for c in self.raw["verify"]])
        self._d = {}
        for name, W in {(c["name"], c["W"]) for c in self.raw.get("drafter", [])}:
            cells = [(c["r"], c.get("L", 0), c["ms"]) for c in self.raw["drafter"] if (c["name"], c["W"]) == (name, W)]
            self._d[(name, W)] = self._model(f"drafter {name} w{W}", cells, ceil=False)
        pl = sorted((c["L"], c["ms"]) for c in self.raw.get("plain", []))
        self._plain = (lambda L: _interp_lin(L, *zip(*pl))) if pl else (lambda L: self._v(1, L))
        self.over = {}
        for o in self.raw.get("overhead", []):
            self.over.setdefault(o["what"], []).append(o)

    def _model(self, key, cells, ceil=True):
        if self.mode in ("table", "table_ceil"):
            return Table(cells, ceil=ceil and self.mode == "table_ceil")
        fit, rep = select(cells)
        self.report[key] = rep
        return fit

    def v(self, r, L):
        return self._v(r, L) + self.off.get("v", 0.0)

    def d(self, name, W, r, L):
        return self._d[(name, W)](r, L) + self.off.get(f"d_{name}", self.off.get("d", 0.0))

    def plain(self, L):
        return self._plain(L) + self.off.get("plain", 0.0)

    def overhead(self, what, x=None):
        """Overhead in ms; entries keyed by L or r are interpolated in that key, missing ones cost 0."""
        rows = self.over.get(what, [])
        if not rows:
            return 0.0 if x is None else np.zeros_like(np.asarray(x, dtype=float))
        key = "L" if "L" in rows[0] else ("r" if "r" in rows[0] else None)
        if key is None or x is None:
            return float(np.mean([o["ms"] for o in rows]))
        pts = sorted((o[key], o["ms"]) for o in rows)
        return _interp_lin(x, *zip(*pts))

    @property
    def drafters(self):
        return sorted(self._d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cost")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    c = Cost(a.cost)
    for k, rep in c.report.items():
        worst = max(rep["cells"], key=lambda x: abs(x["fit_rel_err"]))
        print(f"{k}: steps {rep['steps']} held-out rms {rep['cv_rms']:.3%} (table {rep['table_cv_rms']:.3%}); "
              f"worst cell r={worst['r']} L={worst['L']} {worst['fit_rel_err']:+.2%}; {rep['form']}")
    if a.out:
        json.dump(c.report, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
