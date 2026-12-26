"""
SaladCloud FastAPI worker for LongCat-Video-Avatar.

Endpoints:
  GET  /health         -> Liveness/readiness probe for SaladCloud
  POST /render-chunk   -> Renders one sermon audio chunk + avatar image into an MP4

Environment variables:
  LONGCAT_DIR          Path to cloned meituan-longcat/LongCat-Video repo (default: /workspace/LongCat-Video)
  LONGCAT_MODEL_DIR    Path to downloaded weights (default: /workspace/models/LongCat-Video)
  HF_MODEL_ID          Hugging Face model repo id (default: meituan-longcat/LongCat-Video)
  LONGCAT_CMD_TEMPLATE Optional custom shell command template for LongCat inference.
                       Supports {python}, {longcat_dir}, {model_dir}, {audio}, {image},
                       {prompt}, {resolution}, {output}, {json_input}
  LONGCAT_DRY_RUN      If "1", skips GPU inference and creates a lightweight placeholder MP4 with ffmpeg
  WORKER_API_KEY       If set, requires "Authorization: Bearer <key>" on /render-chunk
  S3_BUCKET            Optional S3/R2 bucket to upload finished MP4 clips
  S3_ENDPOINT_URL      Optional S3-compatible endpoint URL (e.g. Cloudflare R2)
  S3_REGION            Optional S3 region (default: auto)
  S3_PUBLIC_BASE_URL   Optional public base URL for returned object links
"""

from __future__ import annotations

import base64
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Optional

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(title="SaladCloud LongCat-Video-Avatar Worker", version="1.0.0")

LONGCAT_DIR = Path(os.getenv("LONGCAT_DIR", "/workspace/LongCat-Video"))
LONGCAT_MODEL_DIR = Path(os.getenv("LONGCAT_MODEL_DIR", "/workspace/models/LongCat-Video"))
HF_MODEL_ID = os.getenv("HF_MODEL_ID", "meituan-longcat/LongCat-Video")
WORKER_API_KEY = os.getenv("WORKER_API_KEY", "").strip()
DRY_RUN = os.getenv("LONGCAT_DRY_RUN", "0").strip() == "1"


def _resolve_ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg  # type: ignore

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return "ffmpeg"


def _verify_auth(authorization: Optional[str] = Header(default=None)) -> None:
    if not WORKER_API_KEY:
        return
    expected = f"Bearer {WORKER_API_KEY}"
    if authorization != expected:
        raise HTTPException(status_code=401, detail="Invalid or missing Bearer token")


class RenderChunkRequest(BaseModel):
    chunk_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:10])
    audio_b64: Optional[str] = None
    audio_url: Optional[str] = None
    image_b64: Optional[str] = None
    image_url: Optional[str] = None
    prompt: str = (
        "A warm, expressive pastor speaking directly to the camera in a softly lit "
        "church studio, natural gestures, steady eye contact, broadcast lighting."
    )
    resolution: str = "480p"
    return_base64: bool = True
    s3_key_prefix: str = "longcat_chunks"


class RenderChunkResponse(BaseModel):
    chunk_id: str
    status: str
    mode: str
    elapsed_seconds: float
    s3_url: Optional[str] = None
    video_b64: Optional[str] = None
    bytes_size: int


def _download_to(url: str, dest: Path) -> None:
    import requests

    with requests.get(url, stream=True, timeout=120) as resp:
        resp.raise_for_status()
        with dest.open("wb") as fh:
            for block in resp.iter_content(chunk_size=1024 * 1024):
                if block:
                    fh.write(block)


def _write_input_file(
    dest: Path,
    b64_data: Optional[str],
    url: Optional[str],
    label: str,
) -> Path:
    if b64_data:
        dest.write_bytes(base64.b64decode(b64_data))
        return dest
    if url:
        _download_to(url, dest)
        return dest
    raise HTTPException(status_code=400, detail=f"Provide either {label}_b64 or {label}_url")


def _ensure_model_weights() -> None:
    if LONGCAT_MODEL_DIR.exists() and any(LONGCAT_MODEL_DIR.iterdir()):
        return
    from huggingface_hub import snapshot_download

    LONGCAT_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=HF_MODEL_ID,
        local_dir=str(LONGCAT_MODEL_DIR),
        local_dir_use_symlinks=False,
    )


def _discover_avatar_script() -> Optional[Path]:
    candidates = [
        LONGCAT_DIR / "run_demo_avatar_single_lowmem.py",
        LONGCAT_DIR / "run_demo_avatar_single_audio_to_video.py",
        LONGCAT_DIR / "run_demo_avatar_single.py",
    ]
    for path in candidates:
        if path.exists():
            return path
    return None


def _run_dry_run_render(image_path: Path, audio_path: Path, output_path: Path, resolution: str) -> None:
    """Create a real playable MP4 from avatar image + audio chunk without needing a GPU."""
    ffmpeg = _resolve_ffmpeg()
    height = 720 if resolution == "720p" else 480
    cmd = [
        ffmpeg,
        "-y",
        "-loop",
        "1",
        "-i",
        str(image_path),
        "-i",
        str(audio_path),
        "-vf",
        f"scale=-2:{height},format=yuv420p",
        "-c:v",
        "libx264",
        "-tune",
        "stillimage",
        "-preset",
        "veryfast",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        "-shortest",
        str(output_path),
    ]
    subprocess.run(cmd, check=True)


def _run_longcat_inference(
    image_path: Path,
    audio_path: Path,
    output_path: Path,
    prompt: str,
    resolution: str,
    work_dir: Path,
) -> None:
    _ensure_model_weights()

    json_input = work_dir / "input.json"
    json_input.write_text(
        json.dumps(
            {
                "prompt": prompt,
                "cond_image": str(image_path),
                "cond_audio": {"person1": str(audio_path)},
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    custom_tpl = os.getenv("LONGCAT_CMD_TEMPLATE", "").strip()
    if custom_tpl:
        cmd_str = custom_tpl.format(
            python=shlex.quote(sys.executable),
            longcat_dir=shlex.quote(str(LONGCAT_DIR)),
            model_dir=shlex.quote(str(LONGCAT_MODEL_DIR)),
            audio=shlex.quote(str(audio_path)),
            image=shlex.quote(str(image_path)),
            prompt=shlex.quote(prompt),
            resolution=shlex.quote(resolution),
            output=shlex.quote(str(output_path)),
            json_input=shlex.quote(str(json_input)),
        )
        subprocess.run(cmd_str, shell=True, cwd=str(LONGCAT_DIR), check=True)
        return

    script = _discover_avatar_script()
    if not script:
        raise RuntimeError(
            f"No LongCat avatar runner found in {LONGCAT_DIR}. "
            "Set LONGCAT_CMD_TEMPLATE to match your repo revision or run with LONGCAT_DRY_RUN=1."
        )

    out_dir = work_dir / "longcat_out"
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        str(script),
        "--checkpoint_dir",
        str(LONGCAT_MODEL_DIR),
        "--stage_1",
        "ai2v",
        "--input_json",
        str(json_input),
        "--output_dir",
        str(out_dir),
        "--resolution",
        resolution,
    ]
    subprocess.run(cmd, cwd=str(LONGCAT_DIR), check=True)

    mp4s = sorted(out_dir.rglob("*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not mp4s:
        raise RuntimeError("LongCat completed without producing an .mp4 output file.")
    shutil.copy2(mp4s[0], output_path)


def _upload_to_s3(file_path: Path, key: str) -> Optional[str]:
    bucket = os.getenv("S3_BUCKET", "").strip()
    if not bucket:
        return None
    import boto3

    endpoint_url = os.getenv("S3_ENDPOINT_URL", "").strip() or None
    region = os.getenv("S3_REGION", "auto").strip() or "auto"
    public_base = os.getenv("S3_PUBLIC_BASE_URL", "").strip().rstrip("/")

    client = boto3.client("s3", endpoint_url=endpoint_url, region_name=region)
    client.upload_file(str(file_path), bucket, key, ExtraArgs={"ContentType": "video/mp4"})
    if public_base:
        return f"{public_base}/{key}"
    return f"s3://{bucket}/{key}"


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "dry_run": DRY_RUN,
        "longcat_dir_exists": LONGCAT_DIR.exists(),
        "model_dir_exists": LONGCAT_MODEL_DIR.exists(),
    }


@app.post("/render-chunk", response_model=RenderChunkResponse, dependencies=[Depends(_verify_auth)])
def render_chunk(req: RenderChunkRequest) -> RenderChunkResponse:
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix=f"longcat_{req.chunk_id}_") as tmp:
        work_dir = Path(tmp)
        audio_path = _write_input_file(work_dir / "audio.wav", req.audio_b64, req.audio_url, "audio")
        image_path = _write_input_file(work_dir / "avatar.jpg", req.image_b64, req.image_url, "image")
        output_path = work_dir / f"{req.chunk_id}.mp4"

        if DRY_RUN:
            _run_dry_run_render(image_path, audio_path, output_path, req.resolution)
            mode = "dry_run"
        else:
            _run_longcat_inference(image_path, audio_path, output_path, req.prompt, req.resolution, work_dir)
            mode = "longcat_gpu"

        s3_key = f"{req.s3_key_prefix.strip('/')}/{req.chunk_id}.mp4"
        s3_url = _upload_to_s3(output_path, s3_key)
        raw_bytes = output_path.read_bytes()
        video_b64 = base64.b64encode(raw_bytes).decode("ascii") if (req.return_base64 or not s3_url) else None

    elapsed = round(time.perf_counter() - started, 2)
    return RenderChunkResponse(
        chunk_id=req.chunk_id,
        status="completed",
        mode=mode,
        elapsed_seconds=elapsed,
        s3_url=s3_url,
        video_b64=video_b64,
        bytes_size=len(raw_bytes),
    )
