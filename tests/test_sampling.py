"""The guarantee behind 'a sample from the same model': the token sampled at a position depends only on that row's
scores, the seed and the position, not on how many other rows the pass checks."""
import pytest

mx = pytest.importorskip("mlx.core")
models = pytest.importorskip("models")


def test_rows_sample_the_same_token_alone_or_together():
    logits = mx.random.normal((6, 2000), key=mx.random.key(1)) * 3
    positions = list(range(100, 106))
    together = models.sample_rows(logits, positions, seed=7).tolist()
    alone = [models.sample_rows(logits[i:i + 1], [p], seed=7).tolist()[0] for i, p in enumerate(positions)]
    assert together == alone


def test_noise_depends_on_the_position():
    logits = mx.zeros((1, 2000))
    picks = {models.sample_rows(logits, [p], seed=7).tolist()[0] for p in range(20)}
    assert len(picks) > 1


def test_margin_sampler_samples_the_same_token():
    logits = mx.random.normal((4, 2000), key=mx.random.key(2)) * 3
    positions = list(range(50, 54))
    tok, margin = models.sample_margin(logits, positions, seed=7)
    assert tok.tolist() == models.sample_rows(logits, positions, seed=7).tolist()
    assert min(margin.tolist()) >= 0
