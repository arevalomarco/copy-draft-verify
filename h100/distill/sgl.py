"""SGLang server lifecycle, streaming /generate client and crash-safe JSONL, used by gen.py.

Server start, health wait, stop and GPU drain, warm-up and abort follow experiments/tts/run_bs1.py of
the TTS fork (github.com/avinkumarUT/test-time-speculation, Apache-2.0).
"""

import json
import os
import random
import signal
import socket
import subprocess
import time
import urllib.error
import urllib.request

DRAIN_MB = 2000


def log(msg):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def http_json(url, payload=None, timeout=30):
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        body = r.read()
    try:
        return json.loads(body)
    except ValueError:
        return body.decode(errors="replace")


def free_port():
    # Below 45000: SGLang derives SGLANG_GRPC_PORT = port + 10000 and rejects it above 65535, which an
    # OS-assigned ephemeral port (up to 65535) can exceed.
    for port in random.Random().sample(range(20000, 45000), 200):
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", port))
            except OSError:
                continue
            return port
    raise RuntimeError("no free port in 20000-45000")


def own_gpus(rows, visible):
    """The nvidia-smi rows (index, uuid, MiB used) of this job's GPUs.

    Without device cgroups nvidia-smi lists every GPU of the node; CUDA_VISIBLE_DEVICES then names
    ours by index or UUID. With them it lists only ours, possibly renumbered from 0.
    """
    vis = [v.strip() for v in visible.split(",") if v.strip()]
    if not vis or len(rows) <= len(vis):
        return rows
    return [r for r in rows if r[0] in vis or r[1] in vis]


def gpu_used_mb():
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,uuid,memory.used", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    ).stdout
    rows = [[x.strip() for x in line.split(",")] for line in out.splitlines() if line.strip()]
    return [int(r[2]) for r in own_gpus(rows, os.environ.get("CUDA_VISIBLE_DEVICES", ""))]


class Server:
    """An SGLang server whose log is written to node-local `local_log` and appended to `log_path`
    (on the shared file system) by sync_log(), never while a request runs."""

    def __init__(self, cmd, log_path, local_log, port, env=None):
        self.cmd, self.log_path, self.local_log, self.port = (cmd, log_path, local_log, port)
        self.env = {**os.environ, **(env or {})}
        self.proc = None
        self.synced = 0
        self.url = f"http://127.0.0.1:{port}"

    def sync_log(self):
        with open(self.local_log, "rb") as src, open(self.log_path, "ab") as dst:
            src.seek(self.synced)
            data = src.read()
            dst.write(data)
        self.synced += len(data)

    def start(self, timeout):
        os.makedirs(os.path.dirname(self.local_log), exist_ok=True)
        self.log_f = open(self.local_log, "w")
        self.log_f.write(f"\n===== {time.strftime('%F %T')} {' '.join(self.cmd)}\n")
        self.log_f.flush()
        try:
            self.proc = subprocess.Popen(
                self.cmd,
                stdout=self.log_f,
                stderr=subprocess.STDOUT,
                env=self.env,
                start_new_session=True,
            )
        except Exception:
            self.log_f.close()
            raise
        t0 = time.time()
        while time.time() - t0 < timeout:
            if self.proc.poll() is not None:
                return False
            try:
                with urllib.request.urlopen(f"{self.url}/health_generate", timeout=20) as r:
                    if r.status == 200:
                        log(f"server ready in {time.time() - t0:.0f}s (pid {self.proc.pid})")
                        return True
            except Exception:
                pass
            time.sleep(5)
        return False

    def alive(self):
        return self.proc is not None and self.proc.poll() is None

    def stop(self):
        """SIGTERM, then SIGKILL, the server's process group; wait for the GPU to drain."""
        if self.proc is None:
            return

        def killpg(sig):
            try:
                os.killpg(self.proc.pid, sig)
            except ProcessLookupError:
                pass

        killpg(signal.SIGTERM)
        t0 = time.time()
        while time.time() - t0 < 30 and self.proc.poll() is None:
            time.sleep(1)
        # The scheduler and detokenizer are in the launcher's process group and may outlive it.
        killpg(signal.SIGKILL)
        self.log_f.close()
        self.sync_log()
        self.proc = None
        t0 = time.time()
        while time.time() - t0 < 300:
            if all(u < DRAIN_MB for u in gpu_used_mb()):
                return
            time.sleep(5)
        log(f"WARNING: GPU not drained: {gpu_used_mb()} MiB")


def parse_sse(lines, clock):
    """(time, object) for each event of an SGLang /generate stream, up to `data: [DONE]`.

    `clock` is read as soon as an event's line arrives.
    """
    for raw in lines:
        t = clock()
        line = raw.strip()
        if not line.startswith(b"data:"):
            continue
        data = line[len(b"data:") :].strip()
        if data == b"[DONE]":
            return
        obj = json.loads(data)
        if "error" in obj:
            raise RuntimeError(f"server error: {obj['error']}")
        yield t, obj


def collect_stream(events):
    """Concatenate incremental chunks (--incremental-streaming-output: each carries only new ids).

    Returns (output_ids, chunks, final meta_info); chunks are [cumulative tokens, seconds] for
    chunks that carried tokens.
    """
    ids, chunks, meta = [], [], None
    for t, obj in events:
        delta = obj.get("output_ids") or []
        if delta:
            ids.extend(delta)
            chunks.append([len(ids), round(t, 6)])
        meta = obj.get("meta_info", meta)
    if meta is None or not meta.get("finish_reason"):
        raise RuntimeError("stream ended before the request finished")
    return ids, chunks, meta


def stream_generate(url, payload, timeout):
    """POST a streaming /generate request; returns the parsed result and timings."""
    req = urllib.request.Request(
        f"{url}/generate",
        data=json.dumps({**payload, "stream": True}).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        ids, chunks, meta = collect_stream(parse_sse(resp, lambda: time.perf_counter() - t0))
    wall = time.perf_counter() - t0
    return {
        "output_ids": ids,
        "chunks": chunks,
        "wall_s": round(wall, 6),
        "ttft_s": chunks[0][1] if chunks else None,
        "meta_info": meta,
    }


def flush_cache(url, tries=6):
    """POST /flush_cache; it answers 400 while the scheduler is not idle, so retry with backoff."""
    for i in range(tries):
        try:
            return http_json(f"{url}/flush_cache", payload={})
        except urllib.error.HTTPError as e:
            if e.code != 400 or i == tries - 1:
                raise
            time.sleep(0.5 * 2**i)


def latest_by_rid(records):
    """The last record of each rid: a retried request supersedes its earlier error records."""
    return list({r["rid"]: r for r in records}.values())


def repair_jsonl(path):
    """Drop a trailing partial line left by a process killed mid-write."""
    if not os.path.exists(path):
        return
    with open(path, "rb+") as f:
        data = f.read()
        if data and not data.endswith(b"\n"):
            f.truncate(data.rfind(b"\n") + 1)


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def append_jsonl(path, rec):
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")
        f.flush()
        os.fsync(f.fileno())


def write_json(path, obj):
    tmp = f"{path}.tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)
