"""Merge an LM adapter into a temporary copy and optionally reuse an ACE pipeline."""

import json
import os
import shutil
import sys
import tempfile
from argparse import ArgumentParser
from pathlib import Path

# Preserve the current Triton arithmetic default unless the user overrides it.
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from acemusic import generate

models = Path(os.environ["ACE_MODELS"])
adapter = os.environ["ACE_ADAPTER"]


def merge(target, cfg):
    source = models / "lm"
    shutil.copytree(
        source, target,
        ignore=lambda directory, names: [
            name for name in names if name == ".cache"
            or (Path(directory) == source and name.endswith(".safetensors"))
        ]
    )
    with safe_open(adapter, framework="pt") as file:
        meta = file.metadata() or {}
    tensors = load_file(adapter)
    pending = {key[:-2] for key in tensors if key.endswith("/A")}
    if not pending or len(tensors) != 2 * len(pending):
        raise ValueError("Expected ACE Flash LM adapters with /A and /B pairs")
    for shard in source.glob("*.safetensors"):
        weights = load_file(str(shard))
        for path in list(pending):
            key = "model.language_model.layers." + path.replace("/", ".") + ".weight"
            if key in weights:
                a, b = tensors[path + "/A"], tensors[path + "/B"]
                scale = (
                    float(cfg["strength"])
                    * float(meta.get("alpha", a.shape[0]))
                    / a.shape[0]
                )
                weights[key] = (
                    weights[key].float() + scale * (b.float() @ a.float())
                ).to(weights[key].dtype)
                pending.remove(path)
        save_file(weights, str(target / shard.name))
    if pending:
        raise ValueError("Incompatible checkpoint")


def render(folder, destination, cfg, tmp, pipeline=None):
    default = "transformers"
    if os.getenv("ACE_REMOTE_METRICS"):
        default = "nano4" if os.getenv("ACE_LIVE") == "1" else "nano16"
    runtime = cfg.get("runtime", default)
    backend, bits = {"nano16": ("nanovllm", 16), "nano4": ("nanovllm", 4),
                     "transformers": ("transformers", 16)}[runtime]
    print(f"Render engine: {backend} · {bits} bits", flush=True)
    target = models / "lm"
    if adapter:
        target = Path(tmp) / "lm"
        if pipeline is None:
            merge(target, cfg)
    parser = ArgumentParser()
    generate.add_model_arguments(parser)
    args = parser.parse_args(
        [
            "--backend",
            "pytorch",
            "--lm-backend",
            backend,
            "--bits", str(bits),
            "--models",
            str(models),
            "--target",
            str(target),
        ]
    )
    args.caption = cfg["prompt"]
    args.lyrics = cfg["sampleLyrics"]
    args.duration = int(cfg["duration"])
    args.seed = int(cfg["seed"])
    args.out = Path(tmp) / "runs"
    args.quiet = False
    args.score = None
    args.abc = False
    args.whole_song = not (cfg.get("streaming") and os.getenv("ACE_LIVE") == "1")
    preview = folder / "preview.pcm"
    if not args.whole_song:
        import numpy as np

        class LiveSession(generate.Session):
            failed_preview = False

            def append(self, start, values, *, retained=False):
                super().append(start, values, retained=retained)
                if self.failed_preview or not len(values):
                    return
                try:
                    pcm = np.clip(values * 24576, -32768, 32767).astype("<i2")
                    with preview.open("ab" if start else "wb") as stream:
                        stream.write(pcm.tobytes())
                except OSError as error:
                    self.failed_preview = True
                    print("Preview unavailable", error, flush=True)

    session_type = generate.Session if args.whole_song else LiveSession
    options = generate.validate_options(dict(
        caption=args.caption, lyrics=args.lyrics, seed=args.seed, duration=args.duration,
        abc=False, music=True, score=None, sampler="ab3", steps=int(cfg["dit"]),
        cfg_scale=float(cfg["cfg"]), fixed_window=True, streaming=not args.whole_song,
    ))
    staged = destination.with_suffix(".wav.part")
    try:
        with tempfile.TemporaryDirectory(dir=tmp) as work:
            session = session_type(Path(work), options)
            if pipeline is None:
                print("Loading model onto GPU", flush=True)
                pipeline = generate.Pipeline(generate.worker_commands(args), Path(tmp) / "logs",
                                             staged=args.staged, quiet=False)
            else:
                print("Reusing loaded GPU model", flush=True)
            pipeline.run(session)
            if session.status != "complete":
                reason = next((e["message"] for e in reversed(session.events) if e["event"] == "error"), session.status)
                raise RuntimeError(reason)
            audio = generate.committed_pcm(session.pcm)
            if not len(audio):
                raise ValueError("Empty generated audio")
            wav = Path(work) / "music.wav"
            generate.write_wav(audio, wav)
            del audio
            shutil.copyfile(wav, staged)
            staged.replace(destination)
        return pipeline
    except BaseException:
        if pipeline is not None:
            pipeline.close()
        raise
    finally:
        staged.unlink(missing_ok=True)
        preview.unlink(missing_ok=True)


def main():
    generate.configure("cli")
    with tempfile.TemporaryDirectory() as tmp:
        if sys.argv[1] == "--resident":
            import traceback
            pipeline = None
            for line in sys.stdin:
                folder, destination, cfg, log, done = json.loads(line)
                with open(log, "ab") as output:
                    os.dup2(output.fileno(), 1)
                    os.dup2(output.fileno(), 2)
                try:
                    pipeline = render(Path(folder), Path(destination), cfg, tmp, pipeline)
                    print("1/1 · Rendered", flush=True)
                    Path(done).touch()
                except Exception:
                    traceback.print_exc()
                    return 1
            if pipeline is not None:
                pipeline.close()
        else:
            folder = Path(sys.argv[1])
            if sys.argv[3:] == ["--config-stdin"]:
                cfg = json.loads(sys.stdin.buffer.read())
            else:
                cfg = json.loads((folder / "input.json").read_text())["config"]
                if len(sys.argv) > 3 and cfg.get("plans"):
                    cfg = cfg["plans"][int(sys.argv[3])]
            render(folder, Path(sys.argv[2]), cfg, tmp).close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
