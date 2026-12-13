"""One serial Studio pipeline per worker. No GPU imports in the web process."""
import atexit
import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

child = signature = owner = None
guard = threading.RLock()


def loaded():
    proc = child
    return owner if proc and proc.poll() is None else None


def unload():
    global child, signature, owner
    with guard:
        if child and child.poll() is None:
            try:
                child.stdin.close()
                child.wait(timeout=12)
            except (OSError, subprocess.TimeoutExpired):
                child.kill()
                child.wait()
        child = signature = owner = None


atexit.register(unload)


class Render:
    def __init__(self, folder, log, state, env):
        global child, signature, owner
        self.state = state
        self.done = state / ".rendered"
        self.done.unlink(missing_ok=True)
        self.returncode = None
        cfg = json.loads((folder / "input.json").read_text())["config"]
        root = folder.parent
        models = Path(os.path.expanduser(cfg.get("models") or str(root / "models"))).resolve()
        adapter = cfg.get("adapter", "")
        if adapter and not re.fullmatch(r"[a-f0-9]{32}/[\w-]+\.safetensors", adapter):
            raise ValueError("Invalid checkpoint")
        path = root / adapter if adapter else None
        label = path.stem if path else "base"
        identity = (models, adapter, path.stat().st_mtime_ns if path else None,
                    cfg.get("strength") if adapter else None, cfg.get("runtime"))
        if not loaded() or identity != signature:
            unload()
            env.update(ACE_MODELS=str(models), ACE_ADAPTER=str(path or ""), ACE_LIVE="1",
                       ACEMUSIC_LOOP_DEPTH="2", PYTHONUTF8="1")
            if env.get("ACE_REMOTE_METRICS"):
                env.setdefault("TRITON_CACHE_DIR", str(root / ".studio-triton"))
                env.setdefault("ACEMUSIC_COMPILE", "0")
            child = subprocess.Popen(
                [sys.executable, "-u", str(Path(__file__).with_name("generate.py")), "--resident"],
                stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT, env=env)
            signature = identity
        self.proc = child
        owner = folder.name
        (state / "progress").write_text("0/1 · " + label, encoding="utf8")
        message = [str(folder), str(folder / ("01-" + label + ".wav")), cfg, log.name, str(self.done)]
        child.stdin.write((json.dumps(message) + "\n").encode())
        child.stdin.flush()
        if env.get("ACE_REMOTE_METRICS"):
            import telemetry
            threading.Thread(target=telemetry.publish, args=(state, self.finished), daemon=True).start()

    def finished(self):
        return self.returncode is not None

    def poll(self):
        with guard:
            if not self.finished():
                if self.done.exists():
                    (self.state / "progress").write_text("1/1 · Rendered", encoding="utf8")
                    self.returncode = 0
                elif self.proc.poll() is not None:
                    self.returncode = self.proc.returncode or 1
            return self.returncode

    def wait(self):
        while self.poll() is None:
            time.sleep(.3)
        return self.returncode


def start(folder, log, env):
    with guard:
        job = json.loads((folder / "input.json").read_text())
        if job["kind"] == "Studio" and job["config"].get("keepGpu") is True:
            try:
                return Render(folder, log, Path(env.get("ACE_RUN_STATE") or folder), env)
            except Exception:
                unload()
                raise
        unload()
        return subprocess.Popen([sys.executable, "-u", str(Path(__file__).with_name("worker.py")), str(folder)],
                                stdout=log, stderr=subprocess.STDOUT, env=env)


def hold(live, key, deadline):
    """Keep the current invocation alive only while the originating tab renews it."""
    if loaded() != key:
        return
    try:
        while time.monotonic() < deadline and loaded() == key:
            lease = live.get("studio-lease")
            if not lease or time.time() - lease[1] > 65:
                break
            if lease[0] != key and lease[2] == "hold":
                return
            if lease[2] != "hold":
                break
            live.put("studio-ready", (key, time.time()))
            time.sleep(2)
    except Exception as error:
        print("Session renewal failed", type(error).__name__)
    finally:
        try:
            live.put("studio-ready", ("", 0))
        except Exception:
            pass
    unload()


def refresh_volume(volume, live, key):
    """Release incompatible model handles before opening the next job."""
    if loaded():
        wanted = live.get("studio-target:" + key)
        if not wanted or tuple(wanted) != (signature[1], signature[3], signature[4]):
            unload()
    try:
        volume.reload()
    except RuntimeError as exc:
        if "open files" not in str(exc).lower():
            raise
        unload()
        for delay in (.3, 1, 2):
            time.sleep(delay)
            try:
                volume.reload()
                return
            except RuntimeError as retry:
                if "open files" not in str(retry).lower():
                    raise
        raise
