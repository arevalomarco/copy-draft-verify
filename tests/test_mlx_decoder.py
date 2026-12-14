"""Both drafted decoders write the same tokens as plain decoding on a short answer (needs the real models)."""
import os

import pytest

os.environ.setdefault("HF_HUB_OFFLINE", "1")
mx = pytest.importorskip("mlx.core")
pytestmark = pytest.mark.gpu
N, SAME = 48, 24  # multi-row passes round differently, so long texts may drift; the first tokens must agree


@pytest.fixture(scope="module")
def setup():
    import models as C
    from prompts import ALL

    target, tok = C.load_model(C.TARGET)
    drafter, _ = C.load_model(C.STUDENT, 4)
    eos = {int(x) for x in getattr(tok, "eos_token_ids", [tok.eos_token_id])}
    prompt = C.encode(tok, next(t for _, pid, t in ALL if pid == "m7"))
    return target, drafter, prompt, eos


def test_copy_drafts_match_plain(setup):
    import decoder as D

    target, _, prompt, eos = setup
    ref = D.plain(target, prompt, N, 0, eos)[0]
    gen, _, st = D.copy_full(target, prompt, N, 0, eos, 2)
    assert D.first_diff(ref, gen) >= SAME
    assert sum(st["cycle_log"]["accepted"]) == len(gen) == len("".join(st["cycle_log"]["src"]))


def test_three_levels_match_plain(setup):
    import decoder as D

    target, drafter, prompt, eos = setup
    ref = D.plain(target, prompt, N, 0, eos)[0]
    gen, _, st = D.three(target, drafter, prompt, N, 0, eos, 2, 2, 7, 1024)
    assert D.first_diff(ref, gen) >= SAME
    cyc = st["cycle_log"]
    assert sum(cyc["accepted"]) == len(gen) == len("".join(cyc["src"])) and cyc["pos"][0] == len(prompt)
    assert all(k <= c for k, c in zip(cyc["n_copy_kept"], cyc["n_copy"])) and max(cyc["r"]) <= 8


def test_margin_sampling_matches_plain(setup):
    import decoder as D

    target, _, prompt, eos = setup
    ref = D.plain(target, prompt, N, 0, eos)[0]
    gen, _, st = D.plain(target, prompt, N, 0, eos, margin=True)
    assert gen == ref and min(st["cycle_log"]["margin"]) >= 0


def test_teacher_forced_target_reproduces_its_trace(setup):
    import capture
    import decoder as D

    target, _, prompt, eos = setup
    ref = D.plain(target, prompt, N, 0, eos)[0]
    toks, margin = capture.drafts(target, prompt, ref, 0, 0)
    assert (toks == ref).mean() >= 0.9 and len(margin) == len(ref) and (margin >= 0).all()


def uniform_table(act):
    """A policy whose every cell holds the same action: must behave as that fixed setting."""
    return {"id": "u", "L_edges": [64, 128], "g_edges": [1, 2, 4], "acc_edges": [0.3, 0.7],
            "table": [[[list(act) for _ in range(3)] for _ in range(4)] for _ in range(3)]}


def test_table_policy_reproduces_fixed_arms(setup):
    import decoder as D

    target, drafter, prompt, eos = setup
    keys = ("pos", "r", "accepted", "src", "n_copy", "passes")
    fixed = D.three(target, drafter, prompt, N, 0, eos, 2, 2, 7, 1024)
    table = D.three(target, drafter, prompt, N, 0, eos, 0, 0, 0, 1024, D.Policy(uniform_table((2, 2, 7))))
    assert fixed[0] == table[0] and all(fixed[2]["cycle_log"][k] == table[2]["cycle_log"][k] for k in keys)
    copy = D.copy_full(target, prompt, N, 0, eos, 2)
    table = D.three(target, drafter, prompt, N, 0, eos, 0, 0, 0, 1024, D.Policy(uniform_table((2, 0, 8))))
    assert copy[0] == table[0] and all(copy[2]["cycle_log"][k] == table[2]["cycle_log"][k] for k in ("pos", "r", "accepted", "src"))
    assert table[2]["cycle_log"]["act_passes"] == [0] * len(table[2]["cycle_log"]["pos"])


def test_prefilled_prefix_continues_the_run(setup):
    import decoder as D

    target, drafter, prompt, eos = setup
    ref = D.plain(target, prompt, N, 0, eos)[0]
    k = N // 2
    assert D.plain(target, prompt, N, 0, eos, prefix=[])[0] == ref
    cont = D.plain(target, prompt, N - k, 0, eos, prefix=ref[:k])[0]
    assert D.first_diff(ref[k:], cont) >= SAME // 2
    gen, _, st = D.three(target, drafter, prompt, N - k, 0, eos, 2, 2, 7, 1024, prefix=ref[:k])
    assert D.first_diff(cont, gen) >= SAME // 2 and st["cycle_log"]["pos"][0] == len(prompt) + k


def test_margin_gate_bounds_and_drafter_margin(setup):
    import capture
    import decoder as D

    target, drafter, prompt, eos = setup
    keys = ("pos", "r", "accepted", "src", "passes")
    run = lambda spec: D.three(target, drafter, prompt, N, 0, eos, 0, 0, 0, 1024, D.Policy(spec))  # noqa: E731
    gated = {"id": "g", "table": [[[[2, 1, 7]]]], "max_passes": 2}
    never = run({**gated, "margin_stop": [-1.0]})  # never unsure: always the most passes
    assert all(never[2]["cycle_log"][k] == D.three(target, drafter, prompt, N, 0, eos, 2, 2, 7, 1024)[2]["cycle_log"][k] for k in keys)
    always = run({**gated, "margin_stop": [float("inf")]})  # always unsure: the fewest passes
    assert all(always[2]["cycle_log"][k] == D.three(target, drafter, prompt, N, 0, eos, 2, 1, 7, 1024)[2]["cycle_log"][k] for k in keys)
    # the first cycle's stopping margin is the teacher-forced drafter margin at the same position
    ref = D.plain(target, prompt, N, 0, eos)[0]
    cyc = always[2]["cycle_log"]
    a = cyc["accepted"][0] - 1 if cyc["src"][0].endswith("f") else 0
    toks, dm = capture.drafts(drafter, prompt, ref, 1024, 0)
    k = len(cyc["src"][0]) - 1  # index of the drafter's own token in the first cycle's tentative tokens
    assert cyc["accepted"][0] - 1 >= k and always[0][:k] == ref[:k]  # the drafter's own token sat on the true prefix
    mu = min(cyc["mu_last"][0], 6e4)  # a one-token sampling set scores 1e9 apart; traces clip that to 6e4
    assert abs(float(dm[k]) - mu) <= 0.05 + 0.02 * mu, (dm[k], mu, a)


def test_drafter_backlog_after_copy_only_cycles(setup):
    import decoder as D

    target, drafter, prompt, eos = setup
    n = 3000
    spec = {"id": "late", "L_edges": [len(prompt) + n], "table": [[[[2, 0, 8]]], [[[2, 2, 7]]]]}
    gen, _, st = D.three(target, drafter, prompt, n + N, 0, eos, 0, 0, 0, 256, D.Policy(spec))
    cyc = st["cycle_log"]
    later = [i for i, p in enumerate(cyc["pos"]) if p >= len(prompt) + n]
    assert sum(cyc["accepted"]) == len(gen) and later and all(cyc["passes"][i] > 0 for i in later)
    assert sum(cyc["src"][i].count("d") for i in later) > 0
