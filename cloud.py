"""Modal host hooks. The local server never imports this module."""

import json
import time
from flask import request


def connect(portal, process, volume):
    last_refresh = 0

    @portal.app.before_request
    def refresh_cloud():
        nonlocal last_refresh
        if request.path == "/gpu-session":
            return
        if request.path != "/state" and request.method != "POST":
            return
        with portal.lock:
            if time.monotonic() - last_refresh > 2:
                try:
                    volume.reload()
                    last_refresh = time.monotonic()
                except Exception:
                    return
            changed = False
            for key, job in portal.db["jobs"].items():
                if job["status"] not in ("Running", "Paused", "Stopping"):
                    continue
                folder = portal.ROOT / key
                if (folder / "finished").exists():
                    code = int((folder / "finished").read_text())
                    job["status"] = (
                        "Stopped" if code == 42 else "Failed" if code else "Done"
                    )
                    if (folder / "updates.json").exists():
                        for uid, values in json.loads(
                            (folder / "updates.json").read_text()
                        ).items():
                            track = portal.db["tracks"].get(uid)
                            if track and not track["lyrics"].strip():
                                track.update(values)
                    changed = True
                elif portal.live_feed is not None and portal.live_feed.get("error:" + key):
                    job["status"] = "Failed"
                    (folder / "run.log").write_text(
                        "Worker startup or storage synchronization failed. Please retry.",
                        encoding="utf8")
                    changed = True
                elif time.time() - job.get("started", time.time()) > 3900:
                    job["status"] = "Interrupted"
                    changed = True
            if changed:
                portal.save()
                volume.commit()

    @portal.app.after_request
    def publish(response):
        if request.path != "/gpu-session" and request.method == "POST" and response.status_code < 400:
            with portal.lock:
                volume.commit()
                for key, job in portal.db["jobs"].items():
                    if job["status"] == "Queued":
                        job["status"] = "Running"
                        job["started"] = time.time()
                        portal.save()
                        volume.commit()
                        try:
                            if portal.live_feed is not None:
                                # A new job releases the previous invocation. Only
                                # another opted-in Studio render can reuse its model.
                                keep = job["kind"] == "Studio" and job["config"].get("keepGpu") is True
                                if keep:
                                    cfg = job["config"]
                                    adapter = cfg.get("adapter", "")
                                    portal.live_feed.put("studio-target:" + key, (
                                        adapter, cfg.get("strength") if adapter else None, cfg.get("runtime")))
                                portal.live_feed.put("studio-lease", (key, time.time(), "hold" if keep else "stop"))
                            process.spawn(key)
                        except Exception:
                            job["status"] = "Failed"
                            portal.save()
                            volume.commit()
                            raise
        return response
