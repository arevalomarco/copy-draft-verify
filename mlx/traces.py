"""The laptop target's recorded traces (no MLX import, so replays can run without the GPU)."""

import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")


def encode(tok, text):
    p = tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True, tokenize=False, enable_thinking=True)
    return tok.encode(p, add_special_tokens=False)


def load_traces(tok):
    """Plain-decoding traces of mlx-community/Qwen3-4B-4bit with per-position noise, recorded on the M3 Pro:
    dev = data/dev (8 development prompts), bench = data/bench (12 AIME 2024 + 12 LiveCodeBench); 2,500 tokens each."""
    sys.path.insert(0, HERE)
    from prompts import ALL

    out = []
    text = {pid: (kind, t) for kind, pid, t in ALL}
    for f in sorted(glob.glob(os.path.join(DATA, "dev", "decoder_*_s0_0.32.5.json"))):
        d = json.load(open(f))
        kind, t = text[d["id"]]
        out.append({"id": d["id"], "set": "dev", "kind": kind, "seed": d["seed"], "prompt": encode(tok, t), "gen": d["ref"]})
    probs = {p["id"]: p for p in json.load(open(os.path.join(DATA, "problems.json")))}
    for f in sorted(glob.glob(os.path.join(DATA, "bench", "*_s0_n2500.json"))):
        d = json.load(open(f))
        prompt = encode(tok, probs[d["id"]]["text"])
        assert len(prompt) == d["prompt_len"], (d["id"], len(prompt), d["prompt_len"])
        out.append({"id": d["id"], "set": "bench", "kind": d["kind"], "seed": d["seed"], "prompt": prompt, "gen": d["tokens"]["plain"]})
    return out
