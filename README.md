# ACE Music V1 Flash LoRA Trainer

**v1.0.0-alpha.39 · Experimental pre-release**

Created by **[Koby Perez](https://youtube.com/@directedbykobyperez)**

Prepare a song dataset, train a LoRA for the [ACE Music](https://acemusic.ai) V1 Flash language model, then compare checkpoints in a browser using the same prompt and seed. This independent community project runs locally without a Modal account.

[Install](#install) · [Screenshots](#screenshots) · [First run](#first-run) · [Control reference](#control-reference) · [Credits and licensing](#credits-and-licensing)

| Path | Alpha 39 verification |
| --- | --- |
| Linux, Python 3.12, library mode | Installed in a fresh virtual environment. Tested loopback startup, state API, synthetic WAV import, normalization, metadata editing and deletion safeguards. |
| Linux GPU | Dependency resolution passed with pip dry-run. CUDA execution, model downloads, transcription, training, rendering and live playback still need hardware testing. |
| Windows | WSL2 is the intended GPU path. Native batch launchers support library mode only. Neither Windows path has been run in this review. |
| Optional cloud deployment | Experimental and untested in this review. |


## Screenshots

These examples show a hosted session. Local installations use your own hardware and require no Modal account. Select any image to view it at full size.

| Dashboard | Training |
| --- | --- |
| [![Dashboard showing songs, datasets and recent jobs](docs/screenshots/dashboard.webp)](docs/screenshots/dashboard.webp) | [![Training and validation loss over 3,000 steps](docs/screenshots/training.webp)](docs/screenshots/training.webp) |
| **Jobs** | **Studio** |
| [![Checkpoint samples with playback and download options](docs/screenshots/jobs.webp)](docs/screenshots/jobs.webp) | [![Studio waveform, streaming controls, LoRA selection and prompt](docs/screenshots/studio.webp)](docs/screenshots/studio.webp) |

In this run, validation loss was lowest at step 50 while training loss continued to fall. Compare early and late checkpoints by ear before choosing an adapter.

## Audio and metrics

- Import WAV, FLAC, MP3, Ogg Vorbis and Ogg Opus through FFmpeg. Library downloads include WAV, FLAC, MP3, Vorbis (.ogg) and Opus (.opus).
- In Jobs, select **Save graph PNG** for a labeled 1200 × 510 chart or **Export CSV** for every recorded step. Large curves are sampled for display. Every validation observation is retained.
- The gold point marks the lowest validation music loss among evaluated training steps. A tie keeps the earliest minimum. Set at least one validation song and choose an evaluation interval. No validation means no best adapter. Listen to several versions before choosing one.

## Install

For training, use Linux or Ubuntu in WSL2 with a CUDA-capable NVIDIA GPU supporting BF16, a current driver, Git, FFmpeg and Python 3.12 with venv. Start with short clips. A 24 GB GPU may run out of memory for larger jobs. Allow space for the models, a temporary BF16 copy per active render, WAVs and checkpoints. For WSL use the Linux filesystem and check that nvidia-smi works inside WSL.

### Windows via WSL2

From an elevated PowerShell window, run `wsl --install -d Ubuntu-24.04` if needed. Restart when prompted and finish Ubuntu setup. Check `wsl -l -v` for version 2. Install the NVIDIA driver on Windows. In Ubuntu, verify `nvidia-smi` before continuing. Keep the project under your Linux home directory.

### Linux and WSL2

On Ubuntu 24.04, run the following in Bash. If you already extracted the release, enter its directory and skip the clone and cd lines.

```bash
sudo apt update
sudo apt install git ffmpeg python3.12-venv
git clone --branch v1.0.0-alpha.39 https://github.com/directedbykobyperez/ACE-Music-V1-Flash-LoRA-Trainer.git
cd ACE-Music-V1-Flash-LoRA-Trainer
bash install.sh
bash start.sh
```

For optional accelerated convolutions on Linux or WSL2, run `ACE_FAST_CONV=1 bash install.sh`. Building from source requires a compatible CUDA toolkit with nvcc and a C++ compiler. The default local install keeps the PyTorch fallback available. The Modal GPU image builds the extension for A100 and L4 during deployment.

For library-only use on Linux, run `bash install.sh requirements.txt` then `bash start.sh`. On native Windows install Python 3.12 with the py launcher and FFmpeg on PATH. Double-click Install.bat and then Start.bat for library-only mode. Use WSL2 for GPU work. Whisper may require cuBLAS for CUDA 12 and cuDNN 9 on the library path. Consult [Faster-Whisper](https://github.com/SYSTRAN/faster-whisper) for your runtime.

Open http://127.0.0.1:7865 or the alternate address printed by the launcher. PORT sets the preferred port. For a remote host, start with `ACE_NO_BROWSER=1 bash start.sh` and forward the printed port through SSH, e.g. `ssh -N -L 7865:127.0.0.1:7865 user@server`. On mobile use a client with local forwarding. Keep the server on loopback. It has no multi-user authentication.

## First run

1. Review the [ACE Music license and acceptable use policy](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/blob/main/LICENSE) under Models. Choose a dedicated model folder or leave it empty. Download once. This also fetches the pinned community Python helpers. Review them before running. Downloads may update matching files in the selected folder. A pre-existing BF16 installation can be used by pointing at its parent containing lm, dit and decoder. Keep free disk space for temporary files.
2. In Datasets, create a collection and add audio you are authorized to use. Files are decoded to local 48 kHz stereo WAV. Edit captions and lyrics individually or apply a shared caption. Assign one or more distinct tracks to Validation and keep at least one for Train.
3. Use Transcribe missing lyrics to transcribe missing text. Sync computes timed words while keeping edited lyrics. Whisper downloads on first use. Choose a Whisper language code in Datasets or leave it blank for automatic detection per song. The setting applies to transcription and sync. Inspect results before queuing training. Click **Prepare audio for training** to save music tokens for each included track. Already prepared files are skipped. Timings and codes are cached. For shorter clips, lyrics are aligned to recognized words during training. Silent or weak matches can be skipped. This is approximate, especially with backing vocals and repeated sections.
4. In Studio set a sample prompt, lyrics, duration, seed, CFG, DiT steps and adapter strength. Training has a separate seed. Set rank, alpha, AdamW learning rate, clip length, gradient accumulation, total optimizer steps, validation and checkpoint intervals in Training. Microbatch is one. The default preset runs 750 optimizer steps with rank and alpha 64, constant learning rate 0.0001, AdamW betas (0.9, 0.99), 60-second clips and training seed 7. Validation runs every 50 steps when a validation track is available. Every 150 steps the preset saves a checkpoint and renders a 60-second sample with seed 82416. Each sample can request 10–600 seconds. Enable samples to render after each scheduled save including the final step. This adds time and needs disk and CPU RAM. Training takes a snapshot of the dataset text at queue time.
5. Jobs run sequentially. Closing the tab leaves the Python server working. Pause and stop take effect at worker boundaries, not in the middle of a download, step or song. Pause can keep GPU memory allocated. Keep the terminal open until completion. Scheduled and final adapters are saved as safetensors. Validation records music loss on fixed clips and updates best.safetensors when the measured value improves. Best is not a listening score. A training checkpoint initializes a new optimizer, not an exact recovery of a previous run.
6. In Checkpoints, choose **Upload LoRA** for a file on your device. Under **Load from library**, select **Use in Studio** or **Use in Training** on a saved adapter. In Studio, render from the base model or a compatible adapter. Compare accepts multiple versions and uses identical inputs. Find WAVs in Library. Imported safetensors must match the Flash LM layer/projection /A and /B layout used by HoppouAI. Use matching rank and alpha for training. Do not use arbitrary adapters from unrelated architectures.

## Control reference

For a first GPU check, use a short authorized recording, **Random clips**, 10 seconds, rank and alpha 8, two steps, save every two steps and disable samples. Check the job log, loss values and saved adapter before increasing the workload. This checks the pipeline. Two steps are insufficient to judge musical quality.

| Training control | Default | Effect |
| --- | --- | --- |
| Run name, dataset, profiles | Session 01 | Label a job, select its tracks and save reusable settings. Check restored values before starting. |
| Training audio, clip seconds | Random clips, 60 | Choose a 5–600 second window or the full sequence. Full songs ignore clip length. |
| Rank / alpha | 64 / 64 | Rank sets adapter capacity. Alpha divided by rank scales its update. Match both when loading a checkpoint. |
| Training checkpoint | Empty | Initialize from a compatible adapter or start fresh. Optimizer history is reset. |
| Learning rate / total steps | 0.0001 / 750 | Constant AdamW rate and number of optimizer updates. Reduce the rate if loss is unstable. |
| Gradient accumulation | 1 | Average gradients over this many examples per update. Higher values increase work per step. |
| Dropout / weight decay | 0.05 / 0.01 | Randomly omit inputs on the LoRA branch during training and regularize trainable weights. |
| Gradient clipping / AdamW β2 | 1 / 0.99 | Limit gradient norm and control second-moment smoothing. β1 is fixed at 0.9. |
| Training seed | 7 | Seed track order, window selection and PyTorch. Exact reproducibility across devices is unverified. |
| Save / validate every | 150 / 50 | Intervals in optimizer steps. The last step also saves and evaluates available validation tracks. |
| Samples / baseline | On / off | Render sample cards on saves and optionally render the base model first. Inspect the log for skipped renders. |

| Studio control | How to use it |
| --- | --- |
| Prompt / lyrics | Describe genre, instrumentation and tempo. Enter lyrics separately. Use consistent captions when testing a learned trigger. |
| Adapter / strength | Select the base model or a Flash LM adapter. Strength scales the merge from 0 to 2, default 1. |
| Seed / seconds | Default 82416 and 60 seconds. Use -1 to randomize or a fixed seed to compare. Duration range is 10–600 seconds. |
| DiT steps / CFG | Default 15 and 1. Steps control sampling work. CFG controls guidance. Test one change at a time. |
| Runtime | Transformers BF16 is the local default. Nano-vLLM BF16 and INT4 are experimental options. Quantized execution may need additional compatible weights. |
| Streaming / keep GPU | Preview a single Studio job as it renders, or retain a compatible pipeline between renders. Unload to reclaim memory. |

### Troubleshooting

- **Library mode only** — install the GPU dependencies inside the same Linux checkout. Check the active environment with `.venv/bin/python -m pip check`.
- **Out of memory** — unload Studio, shorten clips, reduce rank and disable checkpoint samples. Full songs may also exceed the model context.
- **Alignment failed** — check language, spelling and word timings. Run Sync again after changes. Avoid treating instrumental sections as sung text.
- **Missing output** — inspect Jobs and the job log. Sample generation can fail independently of training.
- **Local regression test** — run `.venv/bin/python test_local.py` from the project root. It uses a temporary workspace and requires FFmpeg.


## Local storage

The workspace folder contains the catalog, profiles, original job settings, normalized audio, timed words, tokens, tools, logs and generated files. Set ACE_HOME before starting to relocate it. Deleting a dataset song removes its working audio and token caches. Prior jobs keep their snapshots. Browser form values are also cached locally. Keep personal data, model files and job folders out of public repositories.

## Credits and licensing

The original trainer is released under the [MIT License](LICENSE) by Koby Perez. See [third-party notices](THIRD_PARTY.md) before downloading models or sharing adapters.

- [ACE Music](https://acemusic.ai) and the [official engine](https://github.com/ACE-Music/ACE-Music-V1-Flash) by TimeDomain. Model weights and derivatives are subject to the ACE Music v1 Flash Community License. When sharing adapters, state that they are based on [ACE Music](https://acemusic.ai) v1 Flash and follow its license, attribution and notice requirements.
- [HoppouAI / BarricadeBandit](https://huggingface.co/HoppouAI/ACE-Music-v1-Flash-LM-HoppouAI-LoRA) published the Flash LM LoRA experiments and the training helpers flashlib.py and lora.py used at runtime. The portal downloads only these two Python files, LICENSE and NOTICE from this repository. HoppouAI’s trained adapters are separate downloads.
- [ManyOtherFunctions](https://huggingface.co/ManyOtherFunctions/Yue2-WannabeTokenizer) published WannabeTokenizer V3 for YuE2. It is an unofficial approximation for this workflow. Accuracy and audio quality can vary.
- [SYSTRAN Faster-Whisper](https://github.com/SYSTRAN/faster-whisper) provides transcription and word timestamps.

The MIT license covers the original portal code only. External dependencies, models, helper scripts and audio retain their own terms. The release contains no model weights, credentials or training songs.

## Optional private Modal deployment

This optional deployment uses a separate Volume, one CPU web container and at most one L4 job at a time. Any submitted job, including a model download, can consume GPU credits. The page polls while open and can keep the CPU active. Jobs time out after one hour including pauses. Timings, cancellation and live file visibility depend on Volume refresh. Use a private workspace. Check the app and Volume names in deploy_modal.py for conflicts before your first deployment.

Install the Modal CLI and authenticate it. Set a long, unique random password at the hidden prompt, then deploy from the extracted directory:

```bash
export STUDIO_PASSWORD_HASH="$(python -c 'import getpass,hashlib; print(hashlib.sha256(getpass.getpass("Studio password: ").encode()).hexdigest())')"
modal deploy deploy_modal.py
unset STUDIO_PASSWORD_HASH
```

Use username `studio` and the password you chose. Only the hash goes to the web image. The cloud deployment always uses the mounted model path. No access tokens belong in this repository.

## Checkpoint samples

In Training, enable Generate checkpoint samples. Add up to eight independent samples with their own prompt, lyrics, duration, seed, CFG, DiT steps and adapter strength. Copy Studio settings fills a card from Studio. Save a profile to reuse all the cards. A random seed is drawn once per card per job, then reused for fair comparisons. The optional baseline batch runs once on the base model before training. Scheduled saves and the final step each render one batch, even when the final step is a scheduled save. Updating best.safetensors alone does not trigger another batch. Samples run sequentially and can significantly extend GPU time. The one-hour cloud timeout includes sampling. Library entries use the checkpoint and sample number.

### Listen during generation

Enable Streaming in Studio, generate one song, then press **Listen live** in Jobs. The first audio arrives after model initialization, planning and the first render window. On Modal, audio also waits for volume synchronization. Disable Streaming for a single whole-song pass. The final WAV is available in Jobs, Studio and Library. Nano-vLLM INT4 is the optional cloud Studio default. Select Nano-vLLM BF16 for unquantized generation or Transformers BF16 for compatibility. Training loads the base language model in BF16 independently of this setting.

### Managing datasets

The dashboard counts datasets containing at least one song. In Datasets, select a collection to rename it or choose Delete dataset and enter its exact name. Deletion removes the imported audio, track metadata, word timings and cached tokens. Original files outside the workspace, job snapshots (which can include lyrics), generated songs and checkpoints remain. Deleting the last dataset creates an empty My songs collection. Anyone with access to the interface can delete datasets. Keep shared deployments access-controlled.

### Reuse the Studio GPU model

**Keep model on GPU after generation** is enabled by default. Uncheck it before generating to release the model after a song. Subsequent Studio songs with the same model directory, engine, adapter and adapter strength can reuse the loaded process. Each song has its own session, prompt, lyrics, seed and output. Switching adapters or engines reloads the pipeline. Use **Unload model** in Studio, Jobs or Dashboard after a render to free the model. On local installations it stays loaded until unloaded, replaced by another task or the server exits.

On the hosted deployment, waiting with the GPU reserved costs money. Keep the originating tab connected. It renews the session every 15 seconds. After a render, missing renewals for 65 seconds release the model, including when a browser sleeps. The session also ends near the one-hour function limit. A subsequent request may start cold if the platform replaces the worker. Releasing model memory and the container shutting down are separate events. Avoid exposing this feature to untrusted visitors.

### Training audio

Choose **Random clips** (default, 60 seconds) or **Full songs** in Training. Start training prepares missing audio tokens for both modes. For clips shorter than a song with lyrics, missing word timestamps are generated with Whisper. The lyrics you entered are preserved. Blank lyrics stay blank unless you use Transcribe missing lyrics first. Full songs uses the complete token sequence, full lyrics and end marker without word alignment. Longer sequences can exceed GPU memory or the model context. Try a short run before committing to a long one. Studio sample duration is independent.
