"""Qwen3-4B's sampled traces for job dist, from one batched SGLang server (bf16, T 0.6, top-p 0.95, top-k 20,
thinking on), to the end of the answer or --cap generated tokens.

Requests go in problems.jsonl order (evaluation problems first, then interleaved AIME and LiveCodeBench), FCFS,
through --conc concurrent streams. One <run>/traces/<id>.npz (prompt, tokens) plus <id>.json per problem.
At the deadline (<run>/gen_deadline, fixed at the first start, so a requeued job keeps the budget) every open
stream is cut and saved with finished = "time"; such prefixes are still valid samples. A restart skips every
problem whose trace ended ("eos" or "cap").
"""

import argparse
import json
import os
import queue
import sys
import threading
import time
import urllib.request

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
from sgl import Server, free_port, http_json, log

TEMP, TOP_P, TOP_K = 0.6, 0.95, 20
MIN_PARTIAL = 1024  # a cut stream shorter than this is not worth keeping


def save_trace(tdir, prob, out_ids, finished, wall):
    stem = os.path.join(tdir, prob["id"])
    with open(stem + ".npz.tmp", "wb") as f:
        np.savez(f, prompt=np.asarray(prob["prompt_ids"], np.int32), tokens=np.asarray(out_ids, np.int32))
    os.replace(stem + ".npz.tmp", stem + ".npz")
    meta = {k: prob[k] for k in ("id", "kind", "split")} | {
        "n": len(out_ids), "prompt_len": len(prob["prompt_ids"]), "finished": finished, "wall_s": round(wall, 1),
        "sampler": {"temperature": TEMP, "top_p": TOP_P, "top_k": TOP_K}, "engine": "sglang", "dtype": "bf16"}
    with open(stem + ".json.tmp", "w") as f:
        json.dump(meta, f)
    os.replace(stem + ".json.tmp", stem + ".json")


def done_ids(tdir):
    out = set()
    for fn in os.listdir(tdir):
        if fn.endswith(".json"):
            m = json.load(open(os.path.join(tdir, fn)))
            if m["finished"] in ("eos", "cap"):
                out.add(m["id"])
    return out


def stream(url, prob, cap, stop):
    """(output ids, finished) of one streaming /generate request; cut when `stop` is set."""
    body = {"rid": prob["id"], "input_ids": prob["prompt_ids"], "stream": True,
            "sampling_params": {"temperature": TEMP, "top_p": TOP_P, "top_k": TOP_K, "max_new_tokens": cap}}
    req = urllib.request.Request(f"{url}/generate", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    ids, finished = [], None
    with urllib.request.urlopen(req, timeout=4 * 3600) as resp:
        for raw in resp:
            line = raw.strip()
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            obj = json.loads(data)
            if "error" in obj:
                raise RuntimeError(obj["error"])
            ids.extend(obj.get("output_ids") or [])
            fr = (obj.get("meta_info") or {}).get("finish_reason")
            if fr:
                kind = fr.get("type") if isinstance(fr, dict) else str(fr)
                finished = {"stop": "eos", "length": "cap"}.get(kind, "time" if stop.is_set() else "error")
            if stop.is_set() and not finished:
                return ids, "time"
    return ids, finished or "error"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--cap", type=int, default=32000)
    ap.add_argument("--minutes", type=float, default=75, help="generation budget from the first start")
    ap.add_argument("--conc", type=int, default=160)
    ap.add_argument("--limit", type=int, default=0, help="only the first N problems (smoke runs)")
    a = ap.parse_args()
    tdir = os.path.join(a.run_dir, "traces")
    os.makedirs(tdir, exist_ok=True)
    probs = [json.loads(line) for line in open(os.path.join(a.run_dir, "problems.jsonl"))]
    if a.limit:
        probs = probs[:a.limit]
    dl_path = os.path.join(a.run_dir, "gen_deadline")
    if not os.path.exists(dl_path):
        with open(dl_path, "w") as f:
            f.write(str(time.time() + a.minutes * 60))
    deadline = float(open(dl_path).read())
    have = done_ids(tdir)
    todo = [p for p in probs if p["id"] not in have]
    log(f"{len(probs)} problems, {len(have)} done, {len(todo)} to run; deadline in {(deadline - time.time()) / 60:.0f} min")
    if not todo or time.time() > deadline:
        return
    port = free_port()
    cmd = [sys.executable, "-m", "sglang.launch_server", "--model-path", a.model, "--dtype", "bfloat16",
           "--mem-fraction-static", "0.80", "--context-length", "40960", "--trust-remote-code",
           "--attention-backend", "fa3", "--schedule-policy", "fcfs", "--max-running-requests", "256",
           "--incremental-streaming-output", "--stream-interval", "128", "--random-seed", "0",
           "--port", str(port)]
    local = os.path.join(os.environ.get("TMPDIR", "/tmp"), f"dist-gen-{os.getpid()}")
    server = Server(cmd, os.path.join(a.run_dir, "server.log"), os.path.join(local, "server.log"), port)
    if not server.start(45 * 60):
        server.stop()
        raise SystemExit("server failed to start; see server.log")
    log(f"server info: {json.dumps(http_json(f'{server.url}/server_info'))[:400]}")
    q = queue.Queue()
    for p in todo:
        q.put(p)
    stop = threading.Event()
    lock = threading.Lock()
    stats = {"done": 0, "tokens": 0, "time": 0, "error": 0}
    t0 = time.time()

    def worker():
        while not stop.is_set():
            try:
                p = q.get_nowait()
            except queue.Empty:
                return
            ts = time.time()
            try:
                ids, fin = stream(server.url, p, a.cap, stop)
            except Exception as e:
                log(f"{p['id']}: {type(e).__name__}: {e}")
                ids, fin = [], "error"
            if fin in ("eos", "cap") or len(ids) >= MIN_PARTIAL:
                save_trace(tdir, p, ids, fin, time.time() - ts)
            with lock:
                stats["done" if fin in ("eos", "cap") else ("time" if fin == "time" else "error")] += 1
                stats["tokens"] += len(ids)

    threads = [threading.Thread(target=worker, daemon=True) for _ in range(a.conc)]
    for t in threads:
        t.start()
    while any(t.is_alive() for t in threads):
        time.sleep(30)
        el = time.time() - t0
        log(f"gen: {stats['done']} done, {q.qsize()} queued, {stats['tokens'] / 1e6:.2f}M tokens, "
            f"{stats['tokens'] / max(el, 1):.0f} tok/s, {el / 60:.1f} min")
        if time.time() > deadline and not stop.is_set():
            log("gen: deadline reached; cutting open streams")
            stop.set()
            try:  # end every running request so the streams return promptly
                http_json(f"{server.url}/abort_request", {"abort_all": True}, timeout=30)
            except Exception as e:
                log(f"abort_request: {e}")
        if stop.is_set() and time.time() > deadline + 300:
            log("gen: streams still open 5 min after the deadline; leaving them")
            break
    server.stop()
    end = time.time() + 60
    for t in threads:
        t.join(timeout=max(0.0, end - time.time()))
    log(f"gen finished: {json.dumps(stats)}")
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)  # a stream thread still blocked would otherwise abort interpreter shutdown


if __name__ == "__main__":
    main()
