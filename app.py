import json
import csv
import secrets
import io
import importlib.util
import os
import socket
import re
import subprocess
import sys
import threading
import time
import telemetry
import resident
import uuid
import webbrowser
from pathlib import Path

from flask import Response, Flask, abort, request, send_from_directory
from waitress import serve

BASE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("ACE_HOME", BASE / "workspace")).resolve()
ROOT.mkdir(parents=True, exist_ok=True)
remote_engine = False
live_feed = None
state = ROOT / "studio.json"
lock = threading.RLock()
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 1024**3
db = (
    json.loads(state.read_text("utf8"))
    if state.exists()
    else dict(
        datasets={"default": "My songs"},
        tracks={},
        profiles={},
        jobs={},
        accepted=False,
    )
)


def save():
    temp = state.with_suffix(".tmp")
    temp.write_text(json.dumps(db, ensure_ascii=False), "utf8")
    temp.replace(state)


@app.before_request
def local_only():
    if request.host.split(":")[0] not in ("localhost", "127.0.0.1"):
        abort(403)
    if request.method != "GET" and request.headers.get("X-Studio") != "1":
        abort(403)


@app.get("/")
def page():
    return app.send_static_file("index.html")


@app.get("/preview/<key>")
def preview_audio(key):
    import wave

    job = db["jobs"].get(key)
    if not job or job["kind"] != "Studio":
        abort(404)
    frame = request.args.get("frame", 0, type=int)
    if not 0 <= frame <= 48000 * 610:
        abort(400)
    folder = ROOT / key
    final = False
    try:
        with (folder / "preview.pcm").open("rb") as stream:
            stream.seek(frame * 4)
            audio = stream.read(960000)
            audio = audio[:len(audio) // 4 * 4]
    except FileNotFoundError:
        audio = b""
        # Finish buffered playback from the 24-bit master after publication.
        path = next(folder.glob("*.wav"), None)
        if path:
            with wave.open(str(path), "rb") as wav:
                if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (2, 3, 48000):
                    abort(415)
                wav.setpos(min(frame, wav.getnframes()))
                raw = wav.readframes(240000)
                result = bytearray(len(raw) // 3 * 2)
                result[::2], result[1::2] = raw[1::3], raw[2::3]
                audio = bytes(result)
                final = wav.tell() >= wav.getnframes()
    return Response(audio, mimetype="application/octet-stream",
                    headers={"Cache-Control": "no-store", "X-End": str(int(final))})


@app.get("/logs/<key>")
def live_log(key):
    job = db["jobs"].get(key)
    if not job:
        abort(404)
    start = max(0, request.args.get("offset", 0, type=int))
    path = ROOT / key / "run.log"
    size = path.stat().st_size if path.is_file() else 0
    packet = None
    if live_feed is not None and job["status"] in ("Running", "Paused", "Stopping"):
        try:
            packet = live_feed.get(key)
        except Exception:
            pass
    if packet and "tail" in packet and packet["offset"] + len(packet["tail"]) > size:
        block = start // 131072 * 131072
        try:
            buf = packet["tail"] if block == packet["offset"] else live_feed.get(f"{key}:{block}")
        except Exception:
            buf = None
        if buf is not None:
            return Response(buf[start-block:], mimetype="text/plain", headers={"Cache-Control":"no-store"})
    if size <= start:
        return Response(b"", mimetype="text/plain", headers={"Cache-Control":"no-store"})
    with path.open("rb") as stream:
        stream.seek(start)
        return Response(stream.read(131072), mimetype="text/plain", headers={"Cache-Control":"no-store"})


@app.get("/file/<path:name>")
def file(name):
    if Path(name).suffix not in (".wav", ".mp3", ".flac", ".safetensors", ".log"):
        abort(404)
    return send_from_directory(ROOT, name, conditional=True)


@app.get("/export/<job_id>/<stem>/<fmt>")
def export_audio(job_id, stem, fmt):
    if (
        job_id not in db["jobs"]
        or not re.fullmatch(r"[a-zA-Z0-9_-]+", stem)
        or fmt not in ("mp3", "flac", "ogg", "opus")
    ):
        abort(404)
    folder = ROOT / job_id
    source = folder / (stem + ".wav")
    if not source.is_file():
        abort(404)
    output = source.with_suffix("." + fmt)
    if not output.exists():
        temporary = folder / ("." + uuid.uuid4().hex + "." + fmt)
        try:
            codec = {
                "mp3": ["-b:a", "320k"],
                "flac": ["-c:a", "flac"],
                "ogg": ["-c:a", "libvorbis", "-q:a", "8"],
                "opus": ["-c:a", "libopus", "-b:a", "192k", "-vbr", "on"],
            }[fmt]
            subprocess.run(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-loglevel",
                    "error",
                    "-i",
                    str(source),
                    *codec,
                    str(temporary),
                ],
                check=True,
            )
            temporary.replace(output)
        finally:
            temporary.unlink(missing_ok=True)
    return send_from_directory(folder, output.name, as_attachment=True)


@app.get("/metrics/<key>.csv")
def metrics_csv(key):
    if key not in db["jobs"]:
        abort(404)
    path = ROOT / key / "metrics.log"
    if not path.exists():
        abort(404)
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["step", "training_loss", "validation_loss"])
    for line in path.read_text().splitlines():
        try:
            writer.writerow(json.loads(line))
        except ValueError:
            continue
    return Response(
        buf.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": f"attachment; filename=loss-{key[:8]}.csv"},
    )


@app.post("/gpu-session")
def gpu_session():
    body = request.get_json()
    key = body.get("id")
    with lock:
        job = db["jobs"].get(key)
        if not job or job["kind"] != "Studio" or not job["config"].get("keepGpu"):
            abort(404)
        if live_feed is not None:
            current = live_feed.get("studio-lease")
            if not current or current[0] != key or current[2] != "hold":
                return {"active": False}
            live_feed.put("studio-lease", (key, time.time(), "stop" if body.get("stop") else "hold"))
        elif body.get("stop") and resident.loaded() == key:
            if job["status"] in ("Running", "Queued", "Paused", "Stopping"):
                abort(409, "Wait for the song to finish.")
            resident.unload()
        return {"active": not body.get("stop")}


@app.get("/state")
def status():
    with lock:
        data = json.loads(json.dumps(db))
        for uid, track in data["tracks"].items():
            track["synced"] = (ROOT / (uid + ".words")).exists()
            track["tokenized"] = (ROOT / (uid + ".codes")).exists()
        data["root"] = str(ROOT)
        data["engine"] = (
            remote_engine or importlib.util.find_spec("acemusic") is not None
        )
        data["gpu"] = gpu
        data["loaded"] = resident.loaded() if not remote_engine else None
        if live_feed is not None and any(j["config"].get("keepGpu") for j in db["jobs"].values()):
            try:
                ready = live_feed.get("studio-ready")
                if ready and abs(time.time() - ready[1]) < 12:
                    data["loaded"] = ready[0]
            except Exception:
                pass
        data["hardware"] = (telemetry.remote_stats(ROOT, data["jobs"])
                            if remote_engine else hardware)
        for key, job in data["jobs"].items():
            folder = ROOT / key
            job["outputs"] = [
                f"{key}/{p.name}"
                for p in sorted(folder.glob("*"))
                if p.suffix in (".wav", ".safetensors") and not p.name.startswith(".")
            ]
            if job["kind"] == "Studio" and job["status"] == "Running":
                try:
                    job["previewSeconds"] = round((folder / "preview.pcm").stat().st_size / 192000, 1)
                except FileNotFoundError:
                    pass
            metrics = folder / "metrics.log"
            if metrics.exists():
                points = metrics.read_text().splitlines()
                stride = max(1, len(points) // 300)
                job["metrics"] = []
                for n, line in enumerate(points):
                    try:
                        point = json.loads(line)
                        if (
                            n % stride == 0
                            or point[2] is not None
                            or n == len(points) - 1
                        ):
                            job["metrics"].append(point)
                    except ValueError:
                        continue
            log = folder / "run.log"
            if log.exists():
                with log.open("rb") as stream:
                    stream.seek(max(0, log.stat().st_size - 3000))
                    job["log"] = stream.read().decode("utf8", "replace")
            if (folder / "progress").exists():
                job["progress"] = (folder / "progress").read_text("utf8")
    if live_feed is not None:
        for key, job in data["jobs"].items():
            if job["status"] not in ("Running", "Paused", "Stopping"):
                continue
            try:
                packet = live_feed.get(key)
                if packet and abs(time.time() - packet["at"]) < 20:
                    job["log"] = packet["log"] or job.get("log", "")
                    job["progress"] = packet.get("progress") or job.get("progress") or "Worker started"
                    if "hardware.json" in packet:
                        hw = json.loads(packet["hardware.json"])
                        if abs(time.time() - hw["at"]) < 20:
                            data["hardware"] = dict(hw, mode="worker")
            except Exception:
                pass  # Volume snapshot remains usable if the live channel is down.
    return data


@app.post("/upload/<dataset>")
def upload(dataset):
    item = request.files["file"]
    uid = uuid.uuid4().hex
    if dataset == "adapter":
        if not item.filename.endswith(".safetensors"):
            abort(400)
        folder = ROOT / uid
        folder.mkdir()
        item.save(folder / "external.safetensors")
        with lock:
            db["jobs"][uid] = dict(
                kind="Import", name=item.filename, status="Done", config={}
            )
            save()
        return {}
    if dataset not in db["datasets"]:
        abort(404)
    path = ROOT / (uid + ".wav")
    raw = ROOT / (uid + ".input")
    try:
        item.save(raw)
        result = subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-protocol_whitelist",
                "file,pipe",
                "-i",
                str(raw),
                "-vn",
                "-ac",
                "2",
                "-ar",
                "48000",
                "-c:a",
                "pcm_s24le",
                str(path),
            ]
        )
        if result.returncode:
            path.unlink(missing_ok=True)
            abort(400, "Unsupported audio")
    finally:
        raw.unlink(missing_ok=True)
    with lock:
        if dataset not in db["datasets"]:
            path.unlink(missing_ok=True)
            abort(409, "Dataset removed during upload.")
        db["tracks"][uid] = dict(
            name=item.filename, dataset=dataset, caption="", lyrics="", role="Train"
        )
        save()
    return {}


def prepare_samples(config):
    if not config.get("samples"):
        return
    plans = config.get("plans")
    if plans is None:
        plans = [
            {
                k: config[k]
                for k in (
                    "prompt",
                    "sampleLyrics",
                    "seed",
                    "duration",
                    "strength",
                    "dit",
                    "cfg",
                )
            }
        ]
    if not isinstance(plans, list) or not 1 <= len(plans) <= 8:
        abort(400, "Choose 1–8 samples per checkpoint.")
    for plan in plans:
        if not isinstance(plan, dict) or not str(plan.get("prompt", "")).strip():
            abort(400, "Each sample needs a prompt.")
        if plan.get("randomSeed"):
            plan["seed"] = str(secrets.randbits(32))
        plan.setdefault("sampleLyrics", "")
        for field, low, high, cast in [
            ("seed", 0, 4294967295, int),
            ("duration", 10, 600, int),
            ("dit", 1, 100, int),
            ("strength", 0, 2, float),
            ("cfg", 1, 20, float),
        ]:
            try:
                if not low <= cast(plan[field]) <= high:
                    raise ValueError
            except (ValueError, TypeError, KeyError, OverflowError):
                abort(400, "Invalid sample " + field)
    config["plans"] = plans


def remove_dataset(key, payload):
    members = {i for i, t in db["tracks"].items() if t["dataset"] == key}
    if (payload.get("confirm") != db["datasets"][key]
            or payload.get("members") != sorted(members)):
        abort(409, "Check the dataset name and song list before deleting.")
    for job in db["jobs"].values():
        if job["status"] in ("Queued", "Running", "Paused", "Stopping") and (
            job.get("config", {}).get("dataset") == key or members.intersection(job.get("tracks", []))
        ):
            abort(409, "This dataset is in use. Wait for the job to finish.")
    if any(not re.fullmatch(r"[a-zA-Z0-9_-]+", uid) for uid in members):
        abort(409, "Invalid song ID. No files removed.")
    datasets, tracks = db["datasets"], db["tracks"]
    staged = {}
    try:
        for uid in members:
            for ext in (".wav", ".codes", ".words"):
                path = ROOT / (uid + ext)
                if path.is_file():
                    target = ROOT / (".deleting-" + uuid.uuid4().hex)
                    path.replace(target)
                    staged[path] = target
        db["tracks"] = {i: t for i, t in tracks.items() if i not in members}
        db["datasets"] = {i: n for i, n in datasets.items() if i != key}
        if not db["datasets"]:
            db["datasets"][uuid.uuid4().hex] = "My songs"
        save()
    except Exception:
        db.update(datasets=datasets, tracks=tracks)
        for path, target in staged.items():
            target.replace(path)
        raise
    for target in staged.values():
        target.unlink(missing_ok=True)


@app.post("/action")
def action():
    payload = request.get_json()
    cmd = payload["cmd"]
    key = payload.get("id", "")
    with lock:
        if cmd == "accept":
            db["accepted"] = True
        elif cmd in ("dataset", "rename_dataset", "delete_dataset"):
            if cmd == "dataset":
                key = uuid.uuid4().hex
            elif key not in db["datasets"] or payload.get("previous") != db["datasets"][key]:
                abort(409, "Dataset changed. Refresh and try again.")
            if cmd == "delete_dataset":
                remove_dataset(key, payload)
                return {"id": key}
            name = payload.get("name")
            if not isinstance(name, str) or not 1 <= len(name.strip()) <= 100 or not name.strip().isprintable():
                abort(400, "Enter a dataset name of 1–100 printable characters.")
            name = name.strip()
            if any(k != key and n.strip().casefold() == name.casefold()
                   for k, n in db["datasets"].items()):
                abort(409, "That dataset name is already in use.")
            db["datasets"][key] = name
        elif cmd == "profile":
            db["profiles"][payload["name"]] = payload["config"]
        elif cmd in ("edit", "delete"):
            if key not in db["tracks"]:
                abort(409, "Song removed. Refresh the page.")
            track = db["tracks"][key]
            if cmd == "delete":
                if any(
                    key in job.get("tracks", [])
                    and job["status"] in ("Queued", "Running", "Paused", "Stopping")
                    for job in db["jobs"].values()
                ):
                    abort(409, "Song in use")
                del db["tracks"][key]
                save()
                for ext in (".wav", ".codes", ".words"):
                    (ROOT / (key + ext)).unlink(missing_ok=True)
            else:
                for field in ("lyrics", "caption", "role", "name"):
                    if field in payload:
                        track[field] = payload[field]
        elif cmd == "remove_failed":
            job = db["jobs"].get(key)
            if not job or job["status"] != "Failed":
                abort(409, "Only failed jobs can be removed from history.")
            # Keep the output index for partial renders and usable checkpoints.
            folder = ROOT / key
            if any(p.suffix in (".wav", ".safetensors") for p in folder.glob("*")):
                job["archived"] = True
            else:
                del db["jobs"][key]
        elif cmd == "queue":
            if remote_engine and any(
                j["status"] in ("Queued", "Running", "Paused", "Stopping")
                for j in db["jobs"].values()
            ):
                abort(409, "Wait for the current cloud job to finish.")
            if not remote_engine and not importlib.util.find_spec("acemusic"):
                abort(
                    400,
                    "Library mode. Run bash install.sh in Linux or WSL2 to install the training engine.",
                )
            if not db["accepted"]:
                abort(400, "Accept the model terms in Models first.")
            kind = payload["kind"]
            if kind not in (
                "Models",
                "Transcribe",
                "Sync",
                "Tokenize",
                "Train",
                "Studio",
                "Compare",
            ):
                abort(400)
            config = payload["config"]
            if kind in ("Studio", "Compare"):
                try:
                    seed = int(str(config["seed"]))
                except (ValueError, KeyError, TypeError):
                    abort(400, "Enter an integer seed.")
                if not -1 <= seed <= 4294967295:
                    abort(400, "Seed must be between -1 and 4294967295.")
                config["seed"] = str(secrets.randbits(32) if seed == -1 else seed)
            if kind != "Studio":
                config.pop("keepGpu", None)
            if kind == "Train":
                if config.get("songMode", "clips") not in ("clips", "full"):
                    abort(400, "Invalid training audio mode.")
                prepare_samples(config)
            if remote_engine:
                config["models"] = ""
            selected = [
                i
                for i, t in db["tracks"].items()
                if t["dataset"] == config["dataset"]
                and t["role"] != "Skip"
                and (not key or key == i)
            ]
            if kind in ("Transcribe", "Sync", "Tokenize", "Train") and not selected:
                abort(400, "This dataset is empty. Choose a dataset with songs or upload audio in Datasets.")
            if kind == "Train" and not any(
                db["tracks"][i]["role"] == "Train" for i in selected
            ):
                abort(400, "Choose a training song.")
            key = uuid.uuid4().hex
            folder = ROOT / key
            folder.mkdir()
            job = dict(
                kind=kind,
                name=config.get("name", ""),
                config=config,
                status="Queued",
                tracks=selected,
            )
            (folder / "input.json").write_text(
                json.dumps(dict(job, rows={i: db["tracks"][i] for i in selected})),
                "utf8",
            )
            db["jobs"][key] = job
        elif cmd in ("pause", "resume", "stop"):
            job = db["jobs"][key]
            if cmd == "stop" and job["status"] == "Queued":
                job["status"] = "Stopped"
            elif job["status"] in ("Running", "Paused"):
                if remote_engine and live_feed is not None:
                    live_feed.put("control:" + key, cmd)
                else:
                    (ROOT / key / "control").write_text(cmd)
                job["status"] = {
                    "pause": "Paused",
                    "resume": "Running",
                    "stop": "Stopping",
                }[cmd]
        else:
            abort(400)
        save()
    return {"id": key}


def queue():
    while True:
        time.sleep(0.6)
        with lock:
            key = next(
                (k for k, j in db["jobs"].items() if j["status"] == "Queued"), None
            )
            if not key:
                continue
            job = db["jobs"][key]
            job["started"] = time.time()
            job["status"] = "Running"
            save()
        folder = ROOT / key
        try:
            with (folder / "run.log").open("ab") as log:
                code = resident.start(folder, log, dict(os.environ, PYTHONUTF8="1")).wait()
            with lock:
                if (folder / "updates.json").exists():
                    updates = json.loads((folder / "updates.json").read_text())
                    for uid, fields in updates.items():
                        if (
                            uid in db["tracks"]
                            and not db["tracks"][uid]["lyrics"].strip()
                        ):
                            db["tracks"][uid].update(fields)
                job["status"] = (
                    "Stopped" if code == 42 else "Failed" if code else "Done"
                )
                save()
        except Exception as error:
            with lock:
                job["status"] = "Failed"
                (folder / "run.log").write_text(str(error), "utf8")
                save()


gpu = "Local server"
hardware = {"mode": "waiting"}


def monitor():
    global hardware
    previous = None
    while True:
        data, previous = telemetry.sample(previous)
        hardware = dict(data, mode="local")
        time.sleep(3)


if __name__ == "__main__":
    import filelock

    with filelock.FileLock(str(ROOT / "server.lock"), timeout=0):
        for job in db["jobs"].values():
            if job["status"] in ("Running", "Paused", "Stopping"):
                job["status"] = "Interrupted"
        save()
        sock = socket.socket()
        try:
            sock.bind(("127.0.0.1", int(os.getenv("PORT", "7865"))))
        except OSError:
            sock.bind(("127.0.0.1", 0))
        sock.listen(128)
        url = f"http://127.0.0.1:{sock.getsockname()[1]}"
        print(url, flush=True)
        threading.Thread(target=monitor, daemon=True).start()
        threading.Thread(target=queue, daemon=True).start()
        if not os.getenv("ACE_NO_BROWSER"):
            threading.Timer(1, webbrowser.open, args=[url]).start()
        serve(app, sockets=[sock], threads=8)
