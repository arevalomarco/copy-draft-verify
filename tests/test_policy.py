"""The decoder's policy table is binned like np.searchsorted(edges, x, side="right") (docs/FORMATS.md section 4)."""
import numpy as np
import pytest

pytest.importorskip("mlx.core")
D = pytest.importorskip("decoder")


def test_policy_bins_like_searchsorted_right():
    spec = {"id": "t", "L_edges": [100, 200], "g_edges": [1, 4], "acc_edges": [0.5],
            "table": [[[[a, b, c] for c in range(2)] for b in range(3)] for a in range(3)]}
    p = D.Policy(spec)
    for L in (0, 100, 150, 200, 999):
        for g in (0, 1, 3, 4, 8):
            for acc in (0.2, 0.5, 0.9):
                want = tuple(int(np.searchsorted(e, x, side="right")) for e, x in zip((spec["L_edges"], spec["g_edges"], spec["acc_edges"]), (L, g, acc)))
                assert p(L, g, acc) == want
