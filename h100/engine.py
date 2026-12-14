"""Qwen3 forward pass on a preallocated KV cache, a per-position Gumbel sampler, and optional CUDA graphs.

The forward is the HF Qwen3 math (same weights, same op order for norms and RoPE) written without the
HF module stack, so a decode step is about 15 kernels per layer and no Python-side cache bookkeeping.
The cache is one buffer per layer of length `maxlen`: rows are written at their positions, and a
rejected draft is undone by not advancing the committed length (stale rows are masked, then overwritten).
"""

import time

import torch
import torch.nn.functional as F

TEMP, TOPP, TOPK = 0.6, 0.95, 20
DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
_M32 = 0xFFFFFFFF


def pick_device(name=None):
    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize()
    elif dev.type == "mps":
        torch.mps.synchronize()


def strict_fp32():
    """fp32 must mean fp32: no TF32 in matmuls (exactness checks depend on it)."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


def load_hf(repo, dtype, dev):
    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM.from_pretrained(repo, dtype=DTYPES[dtype]).to(dev).eval()


def eos_ids(tok):
    s = {tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")}
    if tok.eos_token_id is not None:
        s.add(int(tok.eos_token_id))
    return {int(x) for x in s if x is not None and x >= 0}


def encode_chat(tok, text):
    p = tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True,
                                tokenize=False, enable_thinking=True)
    return tok.encode(p, add_special_tokens=False)


def _mix(x):
    x = x ^ (x >> 16)
    x = (x * 0x45D9F3B) & _M32
    x = x ^ (x >> 16)
    x = (x * 0x45D9F3B) & _M32
    return x ^ (x >> 16)


def gumbel(seed, pos, tok):
    """Gumbel noise as a pure function of (seed, position, token id): no RNG state, so it cannot depend on
    how many rows a pass carries. int64 arithmetic stays below 2^60, so nothing overflows."""
    h = _mix(_mix(_mix(seed & _M32) ^ pos) ^ tok)
    u = ((h >> 8).to(torch.float32) + 0.5) / 16777216.0
    return -torch.log(-torch.log(u))


def sample(logits, out_pos, seed, gap=None):
    """One token per row. logits (n, V); out_pos (n,) int64 = position of the token being sampled.
    Temperature, then top-k, then top-p on the tempered distribution, then Gumbel-max over the kept tokens.
    gap (n,) float32, if given, receives best minus second-best noisy score (inf if one token is kept)."""
    v, idx = torch.topk(logits.float(), TOPK, dim=-1)
    v = v / TEMP
    p = torch.softmax(v, dim=-1)
    keep = (torch.cumsum(p, dim=-1) - p) < TOPP
    score = torch.where(keep, v + gumbel(seed, out_pos[:, None], idx), torch.full_like(v, float("-inf")))
    if gap is not None:
        top = score.topk(2, dim=-1).values
        gap.copy_(top[:, 0] - top[:, 1])
    return idx.gather(1, score.argmax(-1, keepdim=True))[:, 0]


def roundup(x, b):
    return -(-x // b) * b


class Qwen3:
    def __init__(self, hf, maxlen, slots=None):
        """Positions up to maxlen; the cache has `slots` rows (default maxlen, one per position).
        Attention is two matrix products and a softmax: on an H100 the fused scaled_dot_product_attention
        with a boolean mask is slow when a few queries read a long cache (50.8 ms against 8.1 ms at 30,000
        tokens)."""
        cfg = hf.config
        self.dev = next(hf.parameters()).device
        self.dtype = next(hf.parameters()).dtype
        self.hf = hf
        self.H, self.KV = cfg.num_attention_heads, cfg.num_key_value_heads
        self.hd = getattr(cfg, "head_dim", None) or cfg.hidden_size // self.H
        self.G = self.H // self.KV
        self.eps = cfg.rms_norm_eps
        self.scale = self.hd ** -0.5
        m = hf.model
        self.embed = m.embed_tokens.weight
        self.norm = m.norm.weight
        self.lm_head = hf.lm_head.weight
        self.layers = []
        for L in m.layers:
            a, f = L.self_attn, L.mlp
            assert getattr(a.q_proj, "bias", None) is None and getattr(a.o_proj, "bias", None) is None
            self.layers.append(dict(
                ln1=L.input_layernorm.weight, ln2=L.post_attention_layernorm.weight,
                q=a.q_proj.weight, k=a.k_proj.weight, v=a.v_proj.weight, o=a.o_proj.weight,
                qn=a.q_norm.weight, kn=a.k_norm.weight,
                gate=f.gate_proj.weight, up=f.up_proj.weight, down=f.down_proj.weight))
        rot = m.rotary_emb
        self.maxlen = maxlen
        with torch.autocast(device_type=self.dev.type, enabled=False):
            t = torch.arange(maxlen, device=self.dev, dtype=torch.float32)
            fr = t[:, None] * rot.inv_freq.to(self.dev).float()[None, :]
            emb = torch.cat([fr, fr], dim=-1)
            sc = float(getattr(rot, "attention_scaling", 1.0))
            self.cos = (emb.cos() * sc).to(self.dtype)
            self.sin = (emb.sin() * sc).to(self.dtype)
        shape = (1, self.KV, slots or maxlen, self.hd)
        self.kc = [torch.zeros(shape, device=self.dev, dtype=self.dtype) for _ in self.layers]
        self.vc = [torch.zeros(shape, device=self.dev, dtype=self.dtype) for _ in self.layers]
        self.ar = torch.arange(maxlen, device=self.dev)

    def _rms(self, x, w):
        dt = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return w * x.to(dt)

    @staticmethod
    def _rot(x, cos, sin):
        h = x.shape[-1] // 2
        return x * cos + torch.cat((-x[..., h:], x[..., :h]), dim=-1) * sin

    def index(self, positions, kv_len):
        """(cache slots of the rows, (n, keys) visibility mask, keys read): key j is visible to query i iff
        j <= positions[i]."""
        return positions, self.ar[:kv_len][None, :] <= positions[:, None], kv_len

    def forward(self, ids, positions, kv_len=None, logits=True):
        """ids (n,) and positions (n,) int64 on device; rows are written to the cache, and attention reads
        cache slots [0, keys) under the mask from index() (kv_len None: every slot). Returns (n, V) logits in
        the model dtype, or None."""
        n = ids.shape[0]
        slots, mask, keys = self.index(positions, kv_len)
        mask = mask.repeat(self.G, 1)[None, None]  # (1, 1, G*n, keys)
        x = F.embedding(ids, self.embed)[None]  # (1, n, D)
        cos, sin = self.cos[positions][None, None], self.sin[positions][None, None]  # (1, 1, n, hd)
        for li, w in enumerate(self.layers):
            h = self._rms(x, w["ln1"])
            q = self._rms(F.linear(h, w["q"]).view(1, n, self.H, self.hd), w["qn"]).transpose(1, 2)
            k = self._rms(F.linear(h, w["k"]).view(1, n, self.KV, self.hd), w["kn"]).transpose(1, 2)
            v = F.linear(h, w["v"]).view(1, n, self.KV, self.hd).transpose(1, 2)
            q, k = self._rot(q, cos, sin), self._rot(k, cos, sin)
            self.kc[li].index_copy_(2, slots, k)
            self.vc[li].index_copy_(2, slots, v)
            # GQA without copying the cache: query head r*KV.. shares kv head r, so fold the G query heads
            # of each kv head into the query-length axis (matches HF repeat_kv's head order).
            qg = q.reshape(1, self.KV, self.G * n, self.hd)
            s = torch.matmul(qg, self.kc[li][:, :, :keys].transpose(-1, -2)) * self.scale
            s = s.masked_fill(~mask, float("-inf"))
            o = torch.matmul(torch.softmax(s, dim=-1), self.vc[li][:, :, :keys])
            o = o.reshape(1, self.H, n, self.hd).transpose(1, 2).reshape(1, n, self.H * self.hd)
            x = x + F.linear(o, w["o"])
            h = self._rms(x, w["ln2"])
            x = x + F.linear(F.silu(F.linear(h, w["gate"])) * F.linear(h, w["up"]), w["down"])
        if not logits:
            return None
        return F.linear(self._rms(x, self.norm), self.lm_head)[0]

    def prefill(self, toks, chunk=2048, start=0):
        """Write toks at positions start.. into the cache (no logits)."""
        t = torch.tensor(toks, device=self.dev)
        for a in range(0, len(toks), chunk):
            b = min(a + chunk, len(toks))
            pos = self.ar[start + a:start + b]
            self.forward(t[a:b], pos, kv_len=min(self.maxlen, roundup(start + b, 16)), logits=False)
        sync(self.dev)


class Stepper:
    """One decode pass: rows written at positions start..start+n-1, returns the n sampled tokens
    (token for position start+r+1 from row r) as a Python list. Exactly one host sync per call.

    mode 'eager': attention reads roundup(start+n, 16) slots.
    mode 'graph' (CUDA only): one CUDA graph per (n, kv bucket); attention reads the whole bucket.
    gap=True: every call also leaves each row's noisy-score margin (see sample) in self.gap, on the device."""

    def __init__(self, eng, seed, mode="eager", bucket=512, max_rows=16, gap=False):
        self.e, self.mode, self.bucket, self.max_rows = eng, mode, bucket, max_rows
        dev = eng.dev
        self.seed = torch.tensor(seed, device=dev, dtype=torch.int64)
        self.gap = torch.zeros(max_rows, device=dev, dtype=torch.float32) if gap else None
        self.graphs = {}
        if mode == "graph":
            assert dev.type == "cuda", "CUDA graphs need a CUDA device"
            self.ids = torch.zeros(max_rows, device=dev, dtype=torch.int64)
            self.pos = torch.zeros(1, device=dev, dtype=torch.int64)
            self.out = torch.zeros(max_rows, device=dev, dtype=torch.int64)
            self.pool = torch.cuda.graph_pool_handle()

    def kv_len(self, start, n):
        b = 16 if self.mode == "eager" else self.bucket
        return min(self.e.maxlen, roundup(start + n, b))

    def _body(self, n, kv_len):
        positions = self.pos + self.e.ar[:n]
        lg = self.e.forward(self.ids[:n], positions, kv_len)
        self.out[:n].copy_(sample(lg, positions + 1, self.seed, self._gap(n)))

    def _gap(self, n):
        return None if self.gap is None else self.gap[:n]

    def capture(self, n, kv_len, scratch_pos=0):
        """Capture before the cache holds anything that matters: warm-up runs write rows at scratch_pos."""
        if (n, kv_len) in self.graphs:
            return
        self.pos.fill_(scratch_pos)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                self._body(n, kv_len)
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=self.pool):
            self._body(n, kv_len)
        torch.cuda.synchronize()
        self.graphs[(n, kv_len)] = g

    def capture_all(self, ns, maxpos):
        t0 = time.perf_counter()
        for kv in range(self.bucket, roundup(min(self.e.maxlen, maxpos), self.bucket) + 1, self.bucket):
            for n in ns:
                self.capture(n, min(kv, self.e.maxlen))
        return time.perf_counter() - t0

    def __call__(self, rows, start):
        n = len(rows)
        kv = self.kv_len(start, n)
        if self.mode == "graph":
            self.ids[:n].copy_(torch.tensor(rows, dtype=torch.int64), non_blocking=False)
            self.pos.fill_(start)
            if (n, kv) not in self.graphs:
                raise KeyError(f"no graph for rows={n} kv_len={kv}; capture it before timing")
            self.graphs[(n, kv)].replay()
            return self.out[:n].tolist()
        e = self.e
        positions = e.ar[start:start + n]
        lg = e.forward(torch.tensor(rows, device=e.dev), positions, kv)
        return sample(lg, positions + 1, self.seed, self._gap(n)).tolist()
