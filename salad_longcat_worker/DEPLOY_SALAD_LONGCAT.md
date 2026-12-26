# SaladCloud + LongCat-Video-Avatar Setup Guide

This folder gives you a complete, chunked **hybrid A-roll (LongCat) + B-roll** pipeline that runs on **SaladCloud RTX 4090 (24 GB)** containers and can be tested locally first with zero GPU cost.

## Files
* `Dockerfile` — PyTorch 2.4 + CUDA 12.4 container cloning `meituan-longcat/LongCat-Video` and exposing FastAPI on port `8000` (IPv6/IPv4 dual-stack `::` for Salad Container Gateway).
* `server.py` — SaladCloud worker API (`GET /health`, `POST /render-chunk`), with optional S3/R2 upload and `LONGCAT_DRY_RUN=1` mode.
* `sermon_chunker.py` — Splits any sermon audio into 30s chunks, plans A-roll vs B-roll, estimates SaladCloud cost, sends avatar chunks to SaladCloud (or dry-runs locally), and stitches `final_sermon_preview.mp4`.
* `config.example.json` — Sample configuration values.

---

## Step 1: Test Locally Right Now (Free, No GPU)
Run the hybrid chunker + preview stitcher on a real audio file in this workspace:

```powershell
python salad_longcat_worker/sermon_chunker.py `
  --audio generated_audio/autopilot_speech_19797.mp3 `
  --image avatar_host.jpg `
  --chunk-seconds 10 `
  --resolution 480p `
  --dry-run `
  --stitch
```

You'll get:
* `salad_longcat_test_out/manifest.json` — Exact chunk breakdown (A-roll vs B-roll) and cost estimate
* `salad_longcat_test_out/final_sermon_preview.mp4` — Playable preview showing bright portrait = **LongCat A-roll**, dimmed cut = **B-roll slot**

---

## Step 2: Build & Push the Docker Image

**Option A — Automatic via GitHub Actions (No Docker needed locally):**
Push this repo to GitHub and trigger **Actions → Build & Push SaladCloud LongCat Worker** (defined in `.github/workflows/build-salad-longcat.yml`). It pushes directly to:
```text
ghcr.io/YOUR_GITHUB_USER/salad-longcat-avatar:latest
```

**Option B — Local Docker:**
From inside `salad_longcat_worker/`:

```bash
docker build -t YOUR_DOCKERHUB_USER/salad-longcat-avatar:latest .
docker push YOUR_DOCKERHUB_USER/salad-longcat-avatar:latest
```

> **Tip:** Leaving `PREBAKE_MODELS=0` (default) keeps the Docker image much smaller and faster to push. The worker downloads `meituan-longcat/LongCat-Video` into ephemeral storage on first request. If you want faster cold starts on SaladCloud, build with `--build-arg PREBAKE_MODELS=1` (needs a registry that supports large layers).

### B-Roll Options (Scripture Cards or Stock Footage)
* **Default / Custom Scripture Cards:** Automatically renders broadcast-styled scripture cards into every B-roll slot. Customize them with `--scripture-file salad_longcat_worker/scriptures.example.json`.
* **Stock Video/Image B-Roll:** Pass `--broll-dir path/to/clips` containing `.mp4`, `.mov`, `.jpg`, or `.png` files to rotate real footage across B-roll slots.

---

## Step 3: Deploy on SaladCloud
1. Go to **SaladCloud Portal → Container Groups → Create Container Group**.
2. **Image:** `YOUR_DOCKERHUB_USER/salad-longcat-avatar:latest`
3. **Hardware:**
   * **GPU:** `RTX 4090 (24 GB)` *(or RTX 5090)*
   * **vCPU:** `8`
   * **RAM:** `32 GB – 48 GB` *(important for model offloading!)*
   * **Priority:** `Medium` or `High` for testing; `Batch` / `Low` once you're comfortable with retries
4. **Replicas:** Start with **`1`** for your first test (scale to `5–10` for fast parallel 30-min sermons).
5. **Networking:** Enable **Container Gateway**, Port **`8000`**, Health probe **`GET /health`**.
6. **Optional Env Vars:**
   * `WORKER_API_KEY` — Any secret string (pass the same value to `--api-key`).
   * `HF_MODEL_ID` — Override if using a specific quantized/avatar checkpoint (e.g. `meituan-longcat/LongCat-Video-Avatar-1.5` or FP8 repo).
   * `LONGCAT_CMD_TEMPLATE` — Override if your LongCat repo revision uses a different CLI script or low-VRAM flags.
   * `S3_BUCKET`, `S3_ENDPOINT_URL`, `S3_REGION`, `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` — Optional Cloudflare R2 / S3 upload so finished clips survive restarts.
7. Start the container group and wait for the health probe to turn **Healthy**.

---

## Step 4: Test One Real Clip Against SaladCloud
First test a **single short clip** (`480p` is fastest & cheapest):

```powershell
python salad_longcat_worker/sermon_chunker.py `
  --audio generated_audio/autopilot_speech_19797.mp3 `
  --image avatar_host.jpg `
  --chunk-seconds 10 `
  --resolution 480p `
  --salad-url https://YOUR-CONTAINER-ID.salad.cloud `
  --api-key YOUR_SECRET `
  --stitch
```

Once you're happy with lip-sync and speed, switch to `--resolution 720p --chunk-seconds 30 --workers 5` (matching your SaladCloud replica count) for a full sermon.
