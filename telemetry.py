"""Read-only hardware counters. Remote CPU is measured in busy cores."""
import json
import os
from pathlib import Path
import subprocess
import time


def counters(remote):
    if remote:
        usage = os.times()
        return time.monotonic(), usage.user + usage.system
    if os.name == "nt":
        import ctypes
        idle, kernel, user = [ctypes.c_ulonglong() for _ in range(3)]
        if not ctypes.windll.kernel32.GetSystemTimes(
            ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)
        ):
            raise OSError("CPU counters unavailable")
        total = kernel.value + user.value
        return total, total - idle.value
    fields = list(map(int, Path("/proc/stat").read_text().splitlines()[0].split()[1:9]))
    total = sum(fields)
    return total, total - sum(fields[3:5])


def sample(previous=None, remote=False):
    data = {"cpu": None, "at": time.time(), "devices": []}
    current = None
    try:
        current = counters(remote)
        if previous and current[0] > previous[0]:
            busy = (current[1] - previous[1]) / (current[0] - previous[0])
            data["cpu"] = round(max(0, busy) if remote else min(100, max(0, busy*100)), 2)
    except (OSError, ValueError, IndexError):
        pass
    try:
        rows = subprocess.check_output([
            "nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total",
            "--format=csv,noheader,nounits"
        ], timeout=3, stderr=subprocess.DEVNULL, text=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        for row in rows.splitlines():
            name, *numbers = [x.strip() for x in row.split(",")]
            usage, used, total = [int(x) if x.isdigit() else None for x in numbers]
            data["devices"].append(dict(name=name, usage=usage, used=used, total=total))
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    return data, current


def publish(folder, finished=lambda: False):
    previous = None
    while not finished():
        data, previous = sample(previous, True)
        try:
            tmp = folder / ".hardware.tmp"
            tmp.write_text(json.dumps(data))
            tmp.replace(folder / "hardware.json")
        except OSError:
            pass
        time.sleep(3)


def remote_stats(root, jobs):
    for key, job in jobs.items():
        if job["status"] in ("Running", "Paused", "Stopping"):
            try:
                data = json.loads((root / key / "hardware.json").read_text())
                if abs(time.time() - data["at"]) < 20:
                    return dict(data, mode="worker")
            except (OSError, ValueError, KeyError, TypeError):
                pass
            return {"mode": "waiting"}
    return {"mode": "idle"}
