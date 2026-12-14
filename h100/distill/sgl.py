"""SGLang server lifecycle for gen.py: start, health wait, stop and GPU drain.

Adapted from experiments/tts/run_bs1.py of the test-time-speculation fork of SGLang
(github.com/avinkumarUT/test-time-speculation), which is licensed under the Apache License 2.0
(http://www.apache.org/licenses/LICENSE-2.0). This file is a modified version of that code.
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
