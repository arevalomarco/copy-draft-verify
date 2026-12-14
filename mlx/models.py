"""Models of the MLX decoders: the shared sampler, a sliding-window cache, model loading, and the laptop's traces.

Target on the laptop: mlx-community/Qwen3-4B-4bit. Its recorded plain-decoding traces with per-position
noise (the sampler below) are
  dev    data/dev/decoder_<id>_s0_0.32.5.json     8 development prompts, 2,500 tokens ("ref")
  bench  data/bench/<id>_s0_n2500.json            12 AIME 2024 + 12 LiveCodeBench, 2,500 tokens ("plain")
all recorded on the M3 Pro. A drafter is accepted at a position exactly when its token under the same noise
equals the recorded token, so acceptance is measured by teacher-forcing the drafter over these traces.
"""

import os
import sys
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx_lm import load
from mlx_lm.models.cache import KVCache
from mlx_lm.utils import load_model as load_weights

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), "shared")]
TARGET = "mlx-community/Qwen3-4B-4bit"
STUDENT = "Qwen/Qwen3-0.6B"
TEMP, TOPP, TOPK = 0.6, 0.95, 20
# drafter name -> repo or folder; L10 is the distilled drafter (weights only: the tokenizer is the 4B's)
DRAFTERS = {"base": STUDENT, **{n: os.path.join(os.path.dirname(HERE), "h100", "drafters", n) for n in ("L10",)}}


def noisy_scores(logits, positions, seed, temp=TEMP):
    """(candidate ids, noisy scores) of the shared sampler: top-k, top-p, Gumbel noise keyed by position.
    The sample is the candidate with the highest score."""
    x = logits.astype(mx.float32)
    idx = mx.argpartition(-x, kth=TOPK - 1, axis=-1)[:, :TOPK]
    v = mx.take_along_axis(x, idx, axis=-1)
    order = mx.argsort(-v, axis=-1)
    v = mx.take_along_axis(v, order, axis=-1)
    idx = mx.take_along_axis(idx, order, axis=-1)
    p = mx.softmax(v, axis=-1)
    keep = (mx.cumsum(p, axis=-1) - p) < TOPP
    noise = mx.stack([mx.random.gumbel(shape=(x.shape[-1],), key=mx.random.key(seed * 1_000_003 + q)) for q in positions])
    g = mx.take_along_axis(noise, idx, axis=-1)
    return idx, mx.where(keep, v / temp + g, -1e9)


def sample_rows(logits, positions, seed, temp=TEMP):
    idx, score = noisy_scores(logits, positions, seed, temp)
    return mx.take_along_axis(idx, mx.argmax(score, axis=-1, keepdims=True), axis=-1)[:, 0]


def sample_margin(logits, positions, seed):
    """Sampled tokens and the margin of the best noisy score over the second best (small = near-tie)."""
    idx, score = noisy_scores(logits, positions, seed)
    top2 = mx.topk(score, 2, axis=-1)
    return mx.take_along_axis(idx, mx.argmax(score, axis=-1, keepdims=True), axis=-1)[:, 0], top2.max(-1) - top2.min(-1)


class WindowCache:
    """Sliding-window KV cache: the first `sink` slots and the most recent ones. Storage is preallocated for
    sink + window + slack slots and written in place; when it is full, the last `window` slots are moved down
    behind the sink, so a row attends to the sink and to between `window` and `window + slack` recent tokens.
    `offset` keeps counting absolute positions, which is what the rotary embedding needs."""

    def __init__(self, sink, window=1024, slack=1024):
        self.sink, self.window, self.cap = sink, window, sink + window + slack
        self.keys = self.values = None
        self.offset = 0  # absolute position of the next token
        self.n = 0       # slots in use

    def _n_before(self, N):
        return self.sink + self.window if self.n + N > self.cap else self.n

    def update_and_fetch(self, keys, values):
        N = keys.shape[2]
        if self.keys is None:
            B, H, _, D = keys.shape
            self.keys = mx.zeros((B, H, max(self.cap, N), D), keys.dtype)
            self.values = mx.zeros((B, H, max(self.cap, N), values.shape[3]), values.dtype)
        if self.n + N > self.cap:  # compact: keep the sink and the last `window` slots
            a = self.n - self.window
            self.keys[..., self.sink:self.sink + self.window, :] = self.keys[..., a:self.n, :]
            self.values[..., self.sink:self.sink + self.window, :] = self.values[..., a:self.n, :]
            self.n = self.sink + self.window
        self.keys[..., self.n:self.n + N, :] = keys
        self.values[..., self.n:self.n + N, :] = values
        self.n += N
        self.offset += N
        return self.keys[..., :self.n, :], self.values[..., :self.n, :]

    def make_mask(self, N, return_array=False, window_size=None):
        # "causal" aligns the last query with the last key, which is the layout here; unlike an explicit mask
        # array it keeps MLX on its faster kernels (an array mask costs 15 to 25% more and rules out the split one)
        return None if N == 1 else "causal"

    def trim(self, n):  # forget the last n rows (rejected drafts)
        n = min(self.n - self.sink, n)
        self.n -= n
        self.offset -= n
        return n

    @property
    def state(self):
        return self.keys, self.values


def make_cache(model, sink=0, window=0, slack=1024):
    layers = model.layers
    return [WindowCache(sink, window, slack) if window else KVCache() for _ in layers]


def load_model(repo, bits=0, layers=0):
    """mlx-lm model from a repo, a folder or a DRAFTERS name (no tokenizer for a weights-only folder); bits = 4 quantises it in memory (group size 64);
    layers = N keeps N evenly spaced layers (for timing only: an untrained pruned model is not a drafter)."""
    repo = DRAFTERS.get(repo, repo)
    if os.path.isdir(repo) and not os.path.exists(os.path.join(repo, "tokenizer.json")):
        model, tok = load_weights(Path(repo))[0], None
    else:
        model, tok = load(repo)
    if layers and layers < len(model.layers):
        L = len(model.layers)
        keep = sorted({round(i * (L - 1) / (layers - 1)) for i in range(layers)})
        model.model.layers = [model.model.layers[i] for i in keep]
    if bits:
        nn.quantize(model, group_size=64, bits=bits)
    mx.eval(model.parameters())
    return model, tok


from traces import encode  # noqa: E402,F401


def teacher_forced(model, prompt, gen, window=0, chunk=512):
    """Yield (first target position, logits) over the generated positions, with a full or a windowed cache."""
    seq = list(prompt) + list(gen)
    P = len(prompt)
    cache = make_cache(model, sink=P, window=window)
    model(mx.array(seq[:P - 1])[None], cache=cache)
    mx.eval([c.keys for c in cache])
    for a in range(P - 1, len(seq) - 1, chunk):
        b = min(a + chunk, len(seq) - 1)
        lg = model(mx.array(seq[a:b])[None], cache=cache)[0]
        mx.eval(lg)
        yield a + 1, lg
        mx.clear_cache()
