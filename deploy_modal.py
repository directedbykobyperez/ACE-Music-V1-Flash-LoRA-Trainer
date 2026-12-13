import modal
import os
from pathlib import Path

app = modal.App("ace-trainer-example")
volume = modal.Volume.from_name("ace-trainer-example-data", create_if_missing=True)
live = modal.Dict.from_name("ace-trainer-example-live", create_if_missing=True)
base = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg", "git", "ca-certificates")
    .pip_install("flask", "filelock", "rapidfuzz", "waitress")
)
source = Path(__file__).resolve().parent
engine = (
    base.add_local_file(source / "gpu.txt", "/opt/gpu.txt", copy=True)
    .add_local_file(source / "requirements.txt", "/opt/requirements.txt", copy=True)
    .run_commands("cd /opt && pip install -r gpu.txt")
    .apt_install("g++")
    .add_local_file(source / "build_cuda.sh", "/opt/build_cuda.sh", copy=True)
    .run_commands("bash /opt/build_cuda.sh")
)


def package(image):
    for name in ("app.py", "generate.py", "worker.py", "cloud.py", "telemetry.py", "resident.py"):
        image = image.add_local_file(source / name, "/opt/work/" + name)
    return image.add_local_dir(source / "static", "/opt/work/static")


config = dict(
    volumes={"/data": volume}, max_containers=1, scaledown_window=10, timeout=3600
)


@app.function(image=package(engine), gpu="L4", cpu=4, memory=24576, **config)
def process(key):
    return run_job(key)


def run_job(key):
    try:
        return execute_job(key)
    except Exception:
        live.put("error:" + key, True)
        raise


def execute_job(key):
    import subprocess, sys, time

    import threading, tempfile
    if "/opt/work" not in sys.path:
        sys.path.insert(0, "/opt/work")
    import resident
    deadline = time.monotonic() + 3540
    resident.refresh_volume(volume, live, key)
    folder = Path("/data") / key
    local = Path(tempfile.mkdtemp(prefix="ace-run-"))
    def stream():
        sent = 0
        while proc.poll() is None:
            try:
                with Path("/tmp/job.log").open("rb") as stream_log:
                    stream_log.seek(sent)
                    tail = stream_log.read()
                while len(tail) >= 131072:
                    live.put(f"{key}:{sent}", tail[:131072])
                    sent += 131072
                    tail = tail[131072:]
                packet = {"at": time.time(), "log": tail[-3000:].decode("utf8","replace"),
                          "offset": sent, "tail": tail}
                for name in ("hardware.json", "progress"):
                    file = local / name
                    if file.exists():
                        packet[name] = file.read_text()
                live.put(key, packet)
                command = live.get("control:" + key)
                if command in ("pause", "resume", "stop"):
                    tmp = local / "control.tmp"
                    tmp.write_text(command)
                    tmp.replace(local / "control")
            except Exception:
                pass
            time.sleep(3)

    with Path("/tmp/job.log").open("wb") as log:
        proc = resident.start(folder, log, dict(os.environ, PYTHONUTF8="1",
                              ACE_REMOTE_METRICS="1", ACE_RUN_STATE=str(local)))
        threading.Thread(target=stream, daemon=True).start()
        while proc.poll() is None:
            time.sleep(4)
            (folder / "run.log").write_bytes(Path("/tmp/job.log").read_bytes())
            if (local / "progress").exists():
                (folder / "progress").write_bytes((local / "progress").read_bytes())
            volume.commit()
    (folder / "run.log").write_bytes(Path("/tmp/job.log").read_bytes())
    if (local / "progress").exists():
        (folder / "progress").write_bytes((local / "progress").read_bytes())
    (folder / "finished").write_text(str(proc.returncode))
    volume.commit()
    if proc.returncode == 0:
        resident.hold(live, key, deadline)
    return proc.returncode


@app.function(
    image=package(base.env({"PORTAL_HASH": os.getenv("STUDIO_PASSWORD_HASH", "")})),
    volumes={"/data": volume},
    max_containers=1,
    scaledown_window=30,
    timeout=600,
)
@modal.concurrent(max_inputs=12)
@modal.wsgi_app()
def web():
    import sys, hashlib, hmac, threading
    from flask import request, Response

    os.environ["ACE_HOME"] = "/data"
    sys.path.insert(0, "/opt/work")
    import app as portal

    portal.remote_engine = True
    portal.live_feed = live
    portal.gpu = "Modal · L4 on demand"

    def authenticate():
        user = request.authorization
        if (
            not user
            or user.type != "basic"
            or user.username != "studio"
            or not hmac.compare_digest(
                hashlib.sha256((user.password or "").encode()).hexdigest(),
                os.environ["PORTAL_HASH"],
            )
        ):
            return Response(
                "Private studio", 401, {"WWW-Authenticate": 'Basic realm="LoRA Studio"'}
            )
        if request.method != "GET" and request.headers.get("X-Studio") != "1":
            return Response("Forbidden", 403)

    portal.app.before_request_funcs[None] = [authenticate]
    import cloud

    cloud.connect(portal, process, volume)
    return portal.app
