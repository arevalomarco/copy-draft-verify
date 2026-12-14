"""The replay contract on tiny random Qwen3 models (CPU, fp32): the engine matches HF, the three-level decoder
reproduces plain decoding, and a teacher-forced drafter sample equals what the decoder's drafter sampled
wherever its input was the true prefix."""
import os
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
import capture  # noqa: E402
import decoder as D  # noqa: E402
import engine  # noqa: E402


def tiny(layers, seed, std=0.3):
    torch.manual_seed(seed)
    cfg = transformers.Qwen3Config(vocab_size=64, hidden_size=64, intermediate_size=128, num_hidden_layers=layers,
                                   num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=2048)
    hf = transformers.Qwen3ForCausalLM(cfg).eval()
    for p in hf.parameters():
        p.data.normal_(0, std)  # peaked enough that copies and drafts get accepted
    return hf


class Recorder:
    def __init__(self, st):
        self.st, self.e, self.max_rows, self.calls = st, st.e, st.max_rows, []

    def __call__(self, rows, start):
        toks = self.st(rows, start)
        self.calls.append((list(rows), start, toks))
        return toks


@torch.inference_mode()
def test_replay_contract():
    engine.strict_fp32()
    target, drafter = tiny(2, 0), tiny(1, 1)
    ids = torch.arange(40)
    ref = target(ids[None]).logits[0]
    assert torch.allclose(engine.Qwen3(target, 64).forward(ids, ids, 48), ref, atol=1e-4)

    prompt = [5, 6, 7, 8, 9, 5, 6, 7, 8, 9, 10, 11]
    n, window = 400, 16  # longer than the drafter's ring, so its slots wrap
    tst = engine.Stepper(engine.Qwen3(target, 512), seed=3, max_rows=16)
    gen, _, _ = D.plain(tst, prompt, n, set())
    de = D.WindowQwen3(drafter, 512, D.sinkcap_of([(None, prompt)]), window)
    rec = Recorder(D.WindowStepper(de, seed=3, max_rows=16))
    out, _, st, cyc = D.three(tst, rec, prompt, n, set(), 4, 2, 8)
    assert out == gen
    assert st["accepted"] > 0 and sum(cyc["n_copy_kept"]) > 0
    assert sum(cyc["accepted"]) == n and len(cyc["pos"]) == st["cycles"]

    true = prompt + gen
    forced = capture.teacher_forced(D.WindowStepper(D.WindowQwen3(drafter, 512, de.sinkcap, window), seed=3, max_rows=16),
                                    prompt, gen, chunk=16)[0]
    checked = 0
    for rows, start, toks in rec.calls:  # the decoder keeps every cache position below `start` true
        for r, t in enumerate(toks):
            if true[start:start + r + 1] != rows[:r + 1] or start + r + 1 >= len(true):
                break
            assert t == forced[start + r + 1 - len(prompt)]
            checked += 1
    assert checked > n // 2

    spec = {"L_edges": [100], "g_edges": [1, 3], "acc_edges": [0.5],
            "table": [[[[0, 1, 4], [0, 2, 6]], [[4, 2, 8], [4, 2, 8]], [[8, 0, 8], [8, 0, 8]]]] * 2}
    out, _, _, cyc = D.three(tst, rec, prompt, n, set(), 0, 0, 0, policy=D.table_policy(spec))
    assert out == gen
    assert 0 in cyc["act_passes"] and sum(cyc["catchup"]) > 0
    assert all(tuple(spec["table"][int(L >= 100)][int(g >= 1) + int(g >= 3)][int(acc >= 0.5)]) == (c, p, t)
               for L, g, acc, c, p, t in zip(cyc["pos"], cyc["match_len"], cyc["acc"], cyc["act_copy"], cyc["act_passes"], cyc["act_maxt"]))


@torch.inference_mode()
def test_margin_gate():
    engine.strict_fp32()
    target, drafter = tiny(2, 0), tiny(1, 1)
    prompt = [5, 6, 7, 8, 9, 5, 6, 7, 8, 9, 10, 11]
    n, window = 300, 16
    tst = engine.Stepper(engine.Qwen3(target, 512), seed=3, max_rows=16)
    gen, _, _ = D.plain(tst, prompt, n, set())
    de = D.WindowQwen3(drafter, 512, D.sinkcap_of([(None, prompt)]), window)
    dst, gst = D.WindowStepper(de, seed=3, max_rows=16), D.WindowStepper(de, seed=3, max_rows=16, gap=True)

    def cycles(c):
        return {k: v for k, v in c.items() if not k.startswith("ms") and k != "mu_last"}

    plain_spec = {"L_edges": [], "g_edges": [], "acc_edges": [], "table": [[[[4, 2, 8]]]]}
    _, _, _, fixed = D.three(tst, dst, prompt, n, set(), 4, 2, 8)
    _, _, _, same = D.three(tst, dst, prompt, n, set(), 0, 0, 0, policy=D.table_policy(plain_spec), gate=D.margin_gate(plain_spec))
    assert cycles(fixed) == cycles(same)

    spec = dict(plain_spec, L_edges=[100], table=[[[[4, 1, 12]]]] * 2, margin_stop=[2.0, 1.0], max_passes=4, margin_copy=[0.5, 0.5])
    out, _, _, cyc = D.three(tst, gst, prompt, n, set(), 0, 0, 0, policy=D.table_policy(spec), gate=D.margin_gate(spec))
    assert out == gen
    assert {1, 4} & set(cyc["passes"]) and any(1 < p < 4 for p in cyc["passes"])
    forced = capture.teacher_forced(D.WindowStepper(D.WindowQwen3(drafter, 512, de.sinkcap, window), seed=3, max_rows=16, gap=True),
                                    prompt, gen, chunk=16)[1]
    checked = 0
    for start, r, acc_, mu in zip(cyc["pos"], cyc["r"], cyc["accepted"], cyc["mu_last"]):
        own = start + r - 2  # the last tentative token is the drafter's own
        if r > 1 and acc_ >= r - 1 and own - len(prompt) < len(forced):
            assert mu == pytest.approx(float(forced[own - len(prompt)]), rel=1e-2, abs=1e-2)
            checked += 1
    assert checked > 20


@torch.inference_mode()
def test_model_replay_matches_gated_decoder():
    """model/replay.py on a trace (plain tokens, teacher-forced drafts and margins) commits what decoder.three does
    under a section 4b policy with copy-only cells, and catches the drafter up the same way. Peaked weights and the
    target as its own windowed drafter, so that backlogs span several catch-up passes and margin_copy cuts a copy."""
    sys.path.insert(0, os.path.join(os.path.dirname(D.HERE), "model"))
    import policy as PL
    import replay as R

    engine.strict_fp32()
    target = drafter = tiny(2, 0, std=1.0)
    prompt = [5, 6, 7, 8, 9, 5, 6, 7, 8, 9, 10, 11]
    n, window = 300, 16
    tst = engine.Stepper(engine.Qwen3(target, 512), seed=3, max_rows=24)
    gen, _, _ = D.plain(tst, prompt, n, set())
    de = D.WindowQwen3(drafter, 512, D.sinkcap_of([(None, prompt)]), window)
    spec = D.check_policy({"id": "g", "drafter": "x", "W": window, "L_edges": [100], "g_edges": [1, 2], "acc_edges": [],
                           "table": [[[[0, 1, 8]], [[4, 2, 8]], [[8, 0, 8]]]] * 2,
                           "margin_stop": [1.0, 2.0], "max_passes": 4, "margin_copy": [2.0, 2.0]})
    gst = D.WindowStepper(de, seed=3, max_rows=24, gap=True)
    out, _, _, cyc = D.three(tst, gst, prompt, n, set(), 0, 0, 0, policy=D.table_policy(spec), gate=D.margin_gate(spec))
    assert out == gen and 0 in cyc["act_passes"] and max(cyc["catchup"]) >= 3
    draft, marg = capture.teacher_forced(D.WindowStepper(D.WindowQwen3(drafter, 512, de.sinkcap, window), seed=3, max_rows=16, gap=True),
                                         prompt, gen, chunk=16)
    key = ("x", window)
    tr = {"id": "t", "kind": "math", "split": "tuning", "prompt": prompt, "tokens": gen, "finished": "cap",
          "draft": {key: draft}, "dmargin": {key: marg.astype(float)}}
    run = R.replay(tr, PL.TablePolicy(spec), n_tokens=n, catchup=D.CATCHUP)
    assert run.pos == cyc["pos"] and run.acc == cyc["accepted"] and run.catchup == cyc["catchup"]
    full = [i for i, (r, a) in enumerate(zip(cyc["r"], cyc["accepted"])) if a == r]  # every tentative token kept: on the trace
    assert len(full) > 20
    assert [run.passes[i] for i in full] == [cyc["passes"][i] for i in full]
    assert [run.kept[i] for i in full] == [cyc["n_copy_kept"][i] for i in full]


class Oracle:
    """A stepper that samples the true sequence, with chosen drafter margins: every cycle stays on the trace."""

    class E:
        dev = torch.device("cpu")

        def prefill(self, toks):
            pass

        def reset(self, sink):
            pass

    def __init__(self, seq, P, margins=None):
        self.seq, self.P, self.margins, self.e, self.max_rows = seq, P, margins, self.E(), 64
        self.gap = None

    def __call__(self, rows, start):
        out = [self.seq[start + r + 1] for r in range(len(rows))]
        if self.margins is not None:
            self.gap = torch.tensor([float(self.margins[start + r + 1 - self.P]) for r in range(len(rows))])
        return out


def test_model_replay_matches_decoder_cut_and_stop_rules():
    sys.path.insert(0, os.path.join(os.path.dirname(D.HERE), "model"))
    import policy as PL
    import replay as R

    rng = np.random.default_rng(0)
    prompt = list(range(20, 32))
    tokens = [t if rng.random() > 0.1 else int(rng.integers(0, 40)) for t in (list(range(12)) * 40)]
    marg = rng.choice([0.2, 1.5, 3.0, np.inf], size=len(tokens))
    seq = prompt + tokens
    spec = D.check_policy({"id": "o", "drafter": "x", "W": 1024, "L_edges": [200], "g_edges": [1, 3], "acc_edges": [],
                           "table": [[[[0, 1, 8]], [[4, 2, 12]], [[8, 0, 8]]], [[[0, 2, 6]], [[6, 1, 16]], [[6, 0, 6]]]],
                           "margin_stop": [1.0, 2.0], "max_passes": 5, "margin_copy": [1.0, 2.5]})
    _, _, _, cyc = D.three(Oracle(seq, len(prompt)), Oracle(seq, len(prompt), marg), prompt, len(tokens), set(), 0, 0, 0,
                           policy=D.table_policy(spec), gate=D.margin_gate(spec))
    tr = {"id": "t", "kind": "math", "split": "tuning", "prompt": prompt, "tokens": tokens, "finished": "cap",
          "draft": {("x", 1024): np.asarray(tokens)}, "dmargin": {("x", 1024): marg}}
    run = R.replay(tr, PL.TablePolicy(spec), n_tokens=len(tokens), catchup=D.CATCHUP)
    assert sum(cyc["n_copy_kept"]) > 20 and 0 in cyc["act_passes"] and max(cyc["passes"]) == 5
    for k, v in (("pos", "pos"), ("accepted", "acc"), ("passes", "passes"), ("n_copy_kept", "kept"), ("r", "r"), ("catchup", "catchup")):
        assert cyc[k] == getattr(run, v), k
