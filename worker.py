"""Single-job GPU worker. The web process never imports torch."""

import json
import os
import random
import re
import shutil
import subprocess
import sys
import time
import unicodedata
from pathlib import Path

folder = Path(sys.argv[1])
root = folder.parent
run_state = Path(os.environ.get("ACE_RUN_STATE") or folder)
job = json.loads((folder / "input.json").read_text())
cfg = job["config"]
rows = job["rows"]
models = Path(
    os.path.expanduser(cfg.get("models", "") or str(root / "models"))
).resolve()
cache = root / "tools"
os.environ["FLASH_LM"] = str(models / "lm")
os.environ["ACEMUSIC_LOOP_DEPTH"] = "2"
sys.path[:0] = [str(cache / "training"), str(cache / "tokenizer")]


def progress(current, total, message):
    stage(f"{current}/{total} · {message}")


def stage(text):
    print(text, flush=True)
    try:
        tmp = run_state / ".progress.tmp"
        tmp.write_text(text, encoding="utf8")
        tmp.replace(run_state / "progress")
    except OSError as exc:
        print(f"Status write skipped: {exc}", flush=True)


def control():
    signal = run_state / "control"
    while signal.exists():
        cmd = signal.read_text()
        if cmd == "stop":
            raise SystemExit(42)
        if cmd != "pause":
            break
        time.sleep(1)


def download():
    stage("Download · Checking cached files and sizes")
    from huggingface_hub import snapshot_download, hf_hub_download
    from concurrent.futures import ThreadPoolExecutor
    from threading import Lock
    from tqdm import tqdm

    requests = [
        (
            "ACE-Music/ACE-Music-V1-Flash",
            models,
            None,
            ["config.json", "lm/**", "dit/**", "decoder/**"],
        ),
        (
            "ManyOtherFunctions/Yue2-WannabeTokenizer",
            cache / "tokenizer",
            "093dc3d008601abc2c3ae51eceebf61329805a40",
            ["wannabe_tokenizer/**", "WannabeTokenizerV3.safetensors"],
        ),
        (
            "HoppouAI/ACE-Music-v1-Flash-LM-HoppouAI-LoRA",
            cache,
            "c0b16e381a3335277c83dbbda38ceb3d276b8db6",
            ["training/flashlib.py", "training/lora.py", "LICENSE", "NOTICE"],
        ),
    ]
    pending = []
    for repo, target, revision, patterns in requests:
        control()
        stage("Download · Checking " + repo)
        files = snapshot_download(repo, local_dir=target, revision=revision,
                                  allow_patterns=patterns, dry_run=True)
        if not files:
            raise RuntimeError("No files found for " + repo)
        for item in files:
            if item.will_download or not (target / item.filename).is_file():
                pending.append((repo, target, item))
        print(f"{repo} · checked {len(files)} files", flush=True)

    total = sum(item.file_size or 0 for _, _, item in pending)
    known = all(item.file_size is not None for _, _, item in pending)
    values = [0] * len(pending)
    lock = Lock()
    last = 0
    completed = 0

    def fetch(index):
        nonlocal last, completed
        control()
        repo, target, item = pending[index]

        def report(amount, final=False):
            nonlocal last, completed
            with lock:
                values[index] = max(0, min(int(amount), item.file_size or int(amount)))
                if final:
                    completed += 1
                now = time.monotonic()
                if not final and now - last < 1:
                    return
                last = now
                done = sum(values)
                label = f"Download · {done/2**20:,.1f} MiB"
                if known and total:
                    label += f" / {total/2**20:,.1f} MiB · {(total-done)/2**20:,.1f} MiB left"
                label += f" · {completed}/{len(pending)} files · {item.filename}"
                if known and total:
                    progress(done, total, label)
                else:
                    stage(label)

        class FileBar(tqdm):
            def display(self, *args, **kwargs):
                if self.unit == "B" and "downloading bytes" not in (self.desc or "").lower():
                    report(self.n)
                return True

        print("Fetching " + item.filename, flush=True)
        path = hf_hub_download(repo, item.filename, local_dir=target,
                               revision=item.commit_hash, tqdm_class=FileBar)
        size = Path(path).stat().st_size
        if item.file_size is not None and size != item.file_size:
            raise IOError("Unexpected file size: " + item.filename)
        report(size, True)

    if pending:
        if known and total:
            progress(0, total, f"Download · {total/2**20:,.1f} MiB left")
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(fetch, range(len(pending))))
    else:
        print("All model files already cached", flush=True)
    progress(1, 1, "Download · Ready")


def transcribe():
    from faster_whisper import WhisperModel

    model = WhisperModel(
        "large-v3",
        device="cuda",
        compute_type="float16",
        download_root=str(cache / "whisper"),
    )
    updates = {}
    for index, (uid, row) in enumerate(rows.items()):
        control()
        progress(index, len(rows), row["name"])
        segments, _ = model.transcribe(
            str(root / (uid + ".wav")),
            language=(cfg.get("language") or "").strip().lower() or None,
            word_timestamps=True,
            condition_on_previous_text=False,
        )
        segments = list(segments)
        words = [
            (w.word, w.start, w.end) for segment in segments for w in segment.words
        ]
        if not words:
            raise ValueError("Whisper returned no words for " + row["name"])
        timed = root / (uid + ".words")
        tmp = timed.with_suffix(".words.tmp")
        tmp.write_text(json.dumps(words))
        tmp.replace(timed)
        if job["kind"] == "Transcribe" and not row["lyrics"].strip():
            updates[uid] = {"lyrics": "\n".join(s.text.strip() for s in segments)}
    (folder / "updates.json").write_text(json.dumps(updates))
    progress(len(rows), len(rows), "Timed words saved")


def tokenize():
    import torch
    from wannabe_tokenizer import WannabeTokenizer
    from wannabe_tokenizer.audio import load_audio

    encoder = WannabeTokenizer(
        str(cache / "tokenizer/WannabeTokenizerV3.safetensors"), device="cuda"
    )
    for index, (uid, row) in enumerate(rows.items()):
        control()
        progress(index, len(rows), row["name"])
        dest = root / (uid + ".codes")
        if dest.exists() and dest.stat().st_size:
            continue
        with torch.inference_mode():
            audio = load_audio(str(root / (uid + ".wav")))
            codes, _ = encoder.tokenize(audio, level="band", return_gain=True)
        values = codes.squeeze().tolist()
        if (
            abs(len(values) - audio.shape[-1] / 1920) > 100
            or min(values) < 0
            or max(values) > 32767
        ):
            raise ValueError("Invalid music tokens")
        tmp = dest.with_suffix(".tmp")
        tmp.write_text(json.dumps(values))
        tmp.replace(dest)
    progress(len(rows), len(rows), "Tokenized")


def normalize(text):
    return re.findall(
        r"\w+",
        "".join(
            c
            for c in unicodedata.normalize("NFD", text.lower())
            if not unicodedata.combining(c)
        ),
    )


def windows(uid, row):
    from rapidfuzz.distance import Levenshtein

    path = root / (uid + ".codes")
    if not path.exists():
        raise ValueError("Run Tokenize first: " + row["name"])
    codes = json.loads(path.read_text())
    if cfg.get("songMode") == "full":
        return codes, [(0, row["lyrics"])]
    length = min(len(codes), int(cfg["seconds"]) * 25)
    if not row["lyrics"].strip() or length == len(codes):
        return codes, [
            (start, row["lyrics"]) for start in range(0, len(codes) - length + 1, 25)
        ]
    timed = root / (uid + ".words")
    if not timed.exists():
        raise ValueError("Run Sync first: " + row["name"])
    recognized = [
        (word, (a + b) / 2)
        for text, a, b in json.loads(timed.read_text())
        for word in normalize(text)
    ]
    source = []
    lines = []
    section = ""
    for line in row["lyrics"].splitlines():
        if line.strip().startswith("["):
            section = line
        elif normalize(line):
            start = len(source)
            source.extend(normalize(line))
            lines.append((start, len(source), line, section))
    anchors = {}
    for op, a, b, c, d in Levenshtein.opcodes(source, [w for w, t in recognized]):
        if op == "equal":
            anchors.update({i: recognized[c + i - a][1] for i in range(a, b)})
    aligned = []
    for a, b, text, section in lines:
        times = [anchors[i] for i in range(a, b) if i in anchors]
        if times:
            aligned.append(
                ((times[0] + times[-1]) / 2, text, section, len(times), b - a)
            )
    choices = []
    for start in range(0, len(codes) - length + 1, 25):
        sample = []
        previous = ""
        matches = total = 0
        for t, text, tag, hits, size in aligned:
            if start <= t * 25 < start + length:
                if tag != previous:
                    sample.append(tag)
                    previous = tag
                sample.append(text)
                matches += hits
                total += size
        count = sum(start <= t * 25 < start + length for _, t in recognized)
        if matches >= max(4, 0.52 * max(total, count)):
            choices.append((start, "\n".join(sample)))
    if not choices:
        raise ValueError("Check alignment for " + row["name"])
    print(row["name"], len(choices), "eligible windows")
    return codes, choices


def adapter_path(relative):
    if not re.fullmatch(r"[a-f0-9]{32}/[\w-]+\.safetensors", relative):
        raise ValueError("Invalid checkpoint path")
    return root / relative


def render(adapter, label, sample_index=None):
    env = dict(
        os.environ, ACE_MODELS=str(models), ACE_ADAPTER=str(adapter) if adapter else ""
    )
    if job["kind"] == "Studio" and env.get("ACE_REMOTE_METRICS"):
        # Each on-demand Studio run starts a fresh decoder process.
        env.setdefault("TRITON_CACHE_DIR", str(root / ".studio-triton"))
        if cfg.get("streaming"):
            env.setdefault("ACEMUSIC_COMPILE", "0")
    target = folder / (label + ".wav")
    subprocess.run(
        [
            sys.executable,
            str(Path(__file__).with_name("generate.py")),
            str(folder),
            str(target),
            "--config-stdin",
        ],
        env=dict(env, ACE_LIVE="1" if job["kind"] == "Studio" else "0"),
        input=json.dumps(cfg["plans"][sample_index] if sample_index is not None and cfg.get("plans") else cfg).encode("utf8"),
        check=True,
    )


def render_samples(adapter, label):
    plans = cfg.get("plans") or [cfg]
    if len(plans) > 8:
        raise ValueError("Maximum 8 samples")
    for index, plan in enumerate(plans):
        control()
        msg = f"{label} · Sample {index+1}/{len(plans)} · seed {plan['seed']}"
        if label.startswith("step-"):
            progress(int(label[5:]), int(cfg["steps"]), "Training · " + msg)
        else:
            stage(msg)
        try:
            render(adapter, f"{label}-sample-{index+1:02d}", index)
        except subprocess.CalledProcessError:
            print(f"Sample {index+1} failed on {label}. Continuing.", flush=True)


def missing_files(task):
    for uid, row in rows.items():
        if row["role"] == "Skip":
            continue
        codes = root / (uid + ".codes")
        if task == "Tokenize":
            if not codes.is_file() or not codes.stat().st_size:
                yield uid
        elif cfg.get("songMode") != "full" and row["lyrics"].strip():
            words = root / (uid + ".words")
            if (not words.is_file() or not words.stat().st_size) and len(json.loads(codes.read_text())) > int(cfg["seconds"]) * 25:
                yield uid


def prepare_training():
    for task, label in [("Tokenize", "Preparing audio"), ("Sync", "Syncing lyrics with Whisper")]:
        control()
        count = len(list(missing_files(task)))
        if not count:
            continue
        stage(f"{label} · {count} songs")
        # Exit each helper before allocating training weights to release GPU memory.
        code = subprocess.call([sys.executable, "-u", __file__, str(folder), "--prepare", task])
        if code:
            raise SystemExit(code)
    stage("Training data ready")


def train():
    stage("Checking model and training files")
    required = [cache / "training/flashlib.py", cache / "training/lora.py", models / "lm/config.json"]
    if any(missing_files("Tokenize")):
        required.extend([cache / "tokenizer/WannabeTokenizerV3.safetensors",
                         cache / "tokenizer/wannabe_tokenizer/__init__.py"])
    parts = ["lm", "dit", "decoder"] if cfg.get("samples") else ["lm"]
    if not all(f.is_file() and f.stat().st_size for f in required) or not all(
        any(f.stat().st_size for f in (models / part).rglob("*.safetensors")) for part in parts
    ):
        download()
        stage("Model ready · Download complete")
    else:
        stage("Model ready · Using cached weights and training utilities · Download skipped")
    prepare_training()
    stage("Loading training libraries")
    import torch
    from flashlib import load, encode, example_segments, loss_parts
    from lora import add_lora, save_lora, load_lora
    import gc

    full = cfg.get("songMode") == "full"
    stage("Preparing full songs" if full else f"Preparing random clips · {cfg['seconds']}s")
    raw = json.loads((models / "lm/config.json").read_text())
    limit = (raw.get("text_config") or raw).get("max_position_embeddings")
    samples = {uid: windows(uid, row) for uid, row in rows.items()}
    train_ids = [uid for uid, row in rows.items() if row["role"] == "Train"]
    held = [uid for uid in rows if uid not in train_ids]
    steps = int(cfg["steps"])
    rank = int(cfg["rank"])
    alpha = float(cfg["alpha"])
    every = int(cfg["save"])
    batch = int(cfg["accum"])
    if min(steps, every, rank, batch, int(cfg["validate"])) < 1:
        raise ValueError("Training counts must be positive")
    seed = int(cfg.get("trainSeed", cfg["seed"]))
    rng = random.Random(seed)
    torch.manual_seed(seed)
    order = []

    def build():
        stage("Loading ACE Music weights onto GPU")
        tokenizer, model = load()
        model.eval().requires_grad_(False)
        params = add_lora(model, rank, alpha, float(cfg["dropout"]))
        optimizer = torch.optim.AdamW(
            params.values(), lr=float(cfg["lr"]), weight_decay=float(cfg["decay"]),
            betas=(0.9, float(cfg.get("beta2", 0.999))),
        )
        return tokenizer, model, params, optimizer

    if cfg.get("samples") and cfg.get("baseline"):
        render_samples(None, "baseline")
    tokenizer, model, params, optimizer = build()
    if cfg.get("initial"):
        from safetensors import safe_open

        initial = adapter_path(cfg["initial"])
        with safe_open(initial, framework="pt") as file:
            if set(file.keys()) != set(params):
                raise ValueError("Incompatible training checkpoint layout")
        load_lora(params, str(initial))

    def loss(uid, training):
        codes, choices = samples[uid]
        start, lyrics = rng.choice(choices) if training else choices[len(choices) // 2]
        example = dict(
            lyrics=lyrics,
            caption=rows[uid]["caption"],
            codes=codes if full else codes[start : start + int(cfg["seconds"]) * 25],
        )
        ids, kinds = encode(tokenizer, example_segments(example, end=full))
        if limit and len(ids) > limit:
            raise ValueError(f"{rows[uid]['name']} needs {len(ids)} tokens, model limit {limit}. Choose shorter clips.")
        model.loop_injection.write = None
        try:
            result = loss_parts(model, ids, kinds, backward=training, chunk=256)
        except torch.cuda.OutOfMemoryError as exc:
            raise RuntimeError("GPU memory exhausted on " + rows[uid]["name"] + ". Use shorter random clips.") from exc
        model.loop_injection.write = None
        return result["music"]

    def checkpoint(step, name):
        dest = folder / (name + ".safetensors")
        temp = folder / ".writing"
        save_lora(params, str(temp), dict(rank=rank, alpha=alpha, step=step))
        temp.replace(dest)
        progress(step, steps, "Training · Saved " + dest.name)
        return dest

    stage("Warm-up · Computing the first training step")
    started = time.monotonic()
    import threading
    first_done = threading.Event()

    def warmup_status():
        while not first_done.wait(15):
            elapsed = int(time.monotonic() - started)
            print(f"First step pending · {elapsed}s elapsed · waiting for loss", flush=True)

    threading.Thread(target=warmup_status, daemon=True).start()
    best = float("inf")
    for step in range(1, steps + 1):
        control()
        for module in model.modules():
            if type(module).__name__ == "LoRALinear":
                module.train()
        optimizer.zero_grad(set_to_none=True)
        total = 0
        for _ in range(batch):
            if not order:
                order = train_ids.copy()
                rng.shuffle(order)
            total += loss(order.pop(), True)
        for param in params.values():
            if param.grad is not None:
                param.grad.div_(batch)
        torch.nn.utils.clip_grad_norm_(
            params.values(), float(cfg["clip"]), error_if_nonfinite=True
        )
        optimizer.step()
        first_done.set()
        progress(step, steps, f"Training · Loss {total/batch:.4f}")
        validation = None
        if held and (step % int(cfg["validate"]) == 0 or step == steps):
            progress(step, steps, "Training · Validating")
            model.eval()
            with torch.no_grad():
                validation = sum(loss(uid, False) for uid in held) / len(held)
            print("Validation", validation, flush=True)
            if validation < best:
                best = validation
                checkpoint(step, "best")
        with (folder / "metrics.log").open("a") as stream:
            print(json.dumps([step, total / batch, validation]), file=stream)
        if step % every == 0 or step == steps:
            name = f"step-{step:06d}"
            saved = checkpoint(step, name)
            if cfg.get("samples"):
                # Release training allocations before starting the audio pipeline.
                recovery = folder / "optimizer.pt"
                torch.save(optimizer.state_dict(), recovery)
                del model, params, optimizer, module, param
                gc.collect()
                torch.cuda.empty_cache()
                control()
                render_samples(saved, name)
                if step < steps:
                    tokenizer, model, params, optimizer = build()
                    load_lora(params, str(saved))
                    optimizer.load_state_dict(
                        torch.load(recovery, map_location="cpu", weights_only=True)
                    )
                recovery.unlink()


def studio():
    selected = cfg["compare"] if job["kind"] == "Compare" else [cfg["adapter"]]
    if not selected:
        raise ValueError("Choose at least one checkpoint")
    for index, item in enumerate(selected):
        control()
        adapter = adapter_path(item) if item else None
        label = adapter.stem if adapter else "base"
        progress(index, len(selected), label)
        render(adapter, f"{index+1:02d}-{label}")
    progress(len(selected), len(selected), "Rendered")


if __name__ == "__main__":
    if sys.argv[2:3] == ["--prepare"]:
        task = sys.argv[3]
        rows = {uid: rows[uid] for uid in missing_files(task)}
        if rows:
            {"Tokenize": tokenize, "Sync": transcribe}[task]()
        sys.exit(0)
    if os.getenv("ACE_REMOTE_METRICS") == "1":
        import threading
        import telemetry
        threading.Thread(target=telemetry.publish, args=(run_state,), daemon=True).start()
    {
        "Models": download,
        "Transcribe": transcribe,
        "Sync": transcribe,
        "Tokenize": tokenize,
        "Train": train,
        "Studio": studio,
        "Compare": studio,
    }[job["kind"]]()
