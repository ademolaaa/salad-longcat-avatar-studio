"""
Local Sermon Chunker, Hybrid A-Roll/B-Roll Planner, SaladCloud Dispatcher & Stitcher.

Examples:
  # 1. Local dry-run test (no GPU or SaladCloud account required)
  python salad_longcat_worker/sermon_chunker.py ^
      --audio generated_audio/autopilot_speech_19797.mp3 ^
      --image avatar_host.jpg ^
      --chunk-seconds 10 ^
      --dry-run ^
      --stitch

  # 2. Send avatar chunks to your live SaladCloud RTX 4090 gateway
  python salad_longcat_worker/sermon_chunker.py ^
      --audio my_sermon.mp3 ^
      --image avatar_host.jpg ^
      --chunk-seconds 30 ^
      --resolution 720p ^
      --salad-url https://YOUR-ID.salad.cloud ^
      --stitch
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import shutil
import subprocess
import sys
import wave
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional

import requests


def resolve_ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg  # type: ignore

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:
        raise RuntimeError(
            "FFmpeg not found. Install imageio-ffmpeg (`pip install imageio-ffmpeg`) or add ffmpeg to PATH."
        ) from exc


def get_audio_duration_seconds(ffmpeg_exe: str, audio_path: Path) -> float:
    """Convert/inspect duration accurately without requiring ffprobe."""
    if audio_path.suffix.lower() == ".wav":
        try:
            with wave.open(str(audio_path), "rb") as wf:
                return wf.getnframes() / float(wf.getframerate())
        except Exception:
            pass

    proc = subprocess.run(
        [ffmpeg_exe, "-i", str(audio_path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="ignore",
    )
    for line in proc.stderr.splitlines():
        if "Duration:" in line:
            part = line.split("Duration:", 1)[1].split(",", 1)[0].strip()
            h, m, s = part.split(":")
            return int(h) * 3600 + int(m) * 60 + float(s)
    raise RuntimeError(f"Could not detect duration of {audio_path}")


def split_audio_chunks(
    ffmpeg_exe: str,
    audio_path: Path,
    chunks_dir: Path,
    chunk_seconds: int,
) -> List[Path]:
    chunks_dir.mkdir(parents=True, exist_ok=True)
    for old in chunks_dir.glob("chunk_*.wav"):
        old.unlink()

    out_pattern = str(chunks_dir / "chunk_%03d.wav")
    cmd = [
        ffmpeg_exe,
        "-y",
        "-i",
        str(audio_path),
        "-f",
        "segment",
        "-segment_time",
        str(chunk_seconds),
        "-ar",
        "16000",
        "-ac",
        "1",
        "-c:a",
        "pcm_s16le",
        out_pattern,
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return sorted(chunks_dir.glob("chunk_*.wav"))


def build_hybrid_manifest(
    chunk_files: List[Path],
    ffmpeg_exe: str,
    hybrid: bool,
    resolution: str,
    hourly_rate: float,
) -> Dict:
    """
    Hybrid mode keeps the first/last chunk as avatar A-roll and alternates
    every other middle chunk as a B-roll / scripture-card placeholder (~40% A-roll).
    """
    sec_per_vid_sec = 60.0 if resolution == "720p" else 25.0
    entries = []
    avatar_seconds = 0.0
    total_seconds = 0.0

    for idx, wav_path in enumerate(chunk_files):
        dur = round(get_audio_duration_seconds(ffmpeg_exe, wav_path), 2)
        total_seconds += dur
        if not hybrid:
            role = "avatar"
        elif idx == 0 or idx == len(chunk_files) - 1:
            role = "avatar"
        else:
            role = "avatar" if idx % 3 == 0 else "broll"

        if role == "avatar":
            avatar_seconds += dur

        est_gpu_hours = (dur * sec_per_vid_sec) / 3600.0 if role == "avatar" else 0.0
        est_cost = est_gpu_hours * hourly_rate * 1.15  # 15% preemption/overlap buffer

        entries.append(
            {
                "index": idx,
                "chunk_id": wav_path.stem,
                "role": role,
                "audio_file": str(wav_path),
                "duration_seconds": dur,
                "est_gpu_hours": round(est_gpu_hours, 4),
                "est_cost_usd": round(est_cost, 4),
                "video_file": "",
                "status": "pending",
            }
        )

    total_gpu_hours = sum(e["est_gpu_hours"] for e in entries)
    total_cost_usd = sum(e["est_cost_usd"] for e in entries)
    return {
        "resolution": resolution,
        "hybrid_mode": hybrid,
        "hourly_gpu_rate_usd": hourly_rate,
        "total_duration_seconds": round(total_seconds, 2),
        "avatar_duration_seconds": round(avatar_seconds, 2),
        "broll_duration_seconds": round(total_seconds - avatar_seconds, 2),
        "estimated_gpu_hours": round(total_gpu_hours, 3),
        "estimated_cost_usd_with_buffer": round(total_cost_usd, 3),
        "chunks": entries,
    }


DEFAULT_SCRIPTURES = [
    {
        "reference": "PSALM 23:1-3",
        "text": "The Lord is my shepherd; I shall not want. He leads me beside still waters. He restores my soul.",
    },
    {
        "reference": "ISAIAH 40:31",
        "text": "But those who hope in the Lord will renew their strength. They will soar on wings like eagles.",
    },
    {
        "reference": "PHILIPPIANS 4:13",
        "text": "I can do all things through Christ who strengthens me.",
    },
]


def _get_target_dimensions(image_path: Path, resolution: str) -> tuple[int, int]:
    """Compute even (width, height) matching the avatar image aspect ratio."""
    height = 720 if resolution == "720p" else 480
    try:
        from PIL import Image

        with Image.open(image_path) as im:
            w, h = im.size
        width = max(2, int(round((w / float(h)) * height / 2.0)) * 2)
        return width, height
    except Exception:
        return (1280, 720) if resolution == "720p" else (854, 480)


def _load_font(size: int, bold: bool = False):
    from PIL import ImageFont

    candidates = (
        ["C:/Windows/Fonts/georgiab.ttf", "C:/Windows/Fonts/arialbd.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf"]
        if bold
        else ["C:/Windows/Fonts/georgia.ttf", "C:/Windows/Fonts/arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf"]
    )
    for fp in candidates:
        if Path(fp).exists():
            try:
                return ImageFont.truetype(fp, size)
            except Exception:
                pass
    return ImageFont.load_default()


def create_scripture_card_image(
    avatar_image: Path,
    card_out: Path,
    reference: str,
    verse_text: str,
    width: int,
    height: int,
) -> Path:
    """Render a clean broadcast-style scripture card over a softly blurred dark backdrop."""
    import textwrap
    from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

    base = Image.open(avatar_image).convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
    base = base.filter(ImageFilter.GaussianBlur(radius=max(6, height // 40)))
    base = ImageEnhance.Brightness(base).enhance(0.28)
    base = ImageEnhance.Color(base).enhance(0.45)

    overlay = Image.new("RGBA", (width, height), (12, 16, 26, 110))
    canvas = Image.alpha_composite(base.convert("RGBA"), overlay)
    draw = ImageDraw.Draw(canvas)

    # Gold broadcast border frame
    pad = max(18, height // 24)
    gold = (224, 185, 92, 220)
    draw.rectangle([pad, pad, width - pad, height - pad], outline=gold, width=2)

    ref_font = _load_font(max(16, height // 22), bold=True)
    body_font = _load_font(max(18, height // 17), bold=False)

    # Wrap text relative to card width
    wrap_chars = max(18, int((width - pad * 4) / max(10, (height // 32))))
    wrapped = textwrap.fill(f"\"{verse_text.strip()}\"", width=wrap_chars)

    # Measure total block height to center vertically
    ref_bbox = draw.textbbox((0, 0), reference.upper(), font=ref_font)
    ref_h = ref_bbox[3] - ref_bbox[1]
    body_bbox = draw.multiline_textbbox((0, 0), wrapped, font=body_font, align="center", spacing=8)
    body_h = body_bbox[3] - body_bbox[1]
    gap = max(14, height // 28)
    bar_h = 3
    total_h = ref_h + gap + bar_h + gap + body_h
    y = (height - total_h) // 2

    ref_w = ref_bbox[2] - ref_bbox[0]
    draw.text(((width - ref_w) // 2, y), reference.upper(), fill=(242, 206, 112, 255), font=ref_font)
    y += ref_h + gap

    bar_w = max(60, width // 5)
    draw.rectangle([(width - bar_w) // 2, y, (width + bar_w) // 2, y + bar_h], fill=gold)
    y += bar_h + gap

    body_w = body_bbox[2] - body_bbox[0]
    draw.multiline_text(
        ((width - body_w) // 2, y),
        wrapped,
        fill=(248, 248, 250, 255),
        font=body_font,
        align="center",
        spacing=8,
    )

    canvas.convert("RGB").save(card_out, quality=95)
    return card_out


def render_local_preview_clip(
    ffmpeg_exe: str,
    image_path: Path,
    audio_path: Path,
    output_path: Path,
    width: int,
    height: int,
    is_video_bg: bool = False,
) -> None:
    """Create a real playable MP4 synced to the chunk audio at exact target dimensions."""
    vf = (
        f"scale={width}:{height}:force_original_aspect_ratio=increase,"
        f"crop={width}:{height},format=yuv420p"
    )
    input_args = ["-stream_loop", "-1", "-i", str(image_path)] if is_video_bg else ["-loop", "1", "-i", str(image_path)]
    cmd = [
        ffmpeg_exe,
        "-y",
        *input_args,
        "-i",
        str(audio_path),
        "-vf",
        vf,
        "-c:v",
        "libx264",
        "-tune",
        "stillimage" if not is_video_bg else "fastdecode",
        "-preset",
        "veryfast",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        "-ar",
        "44100",
        "-ac",
        "2",
        "-shortest",
        str(output_path),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)



def dispatch_chunk_to_salad(
    entry: Dict,
    salad_url: str,
    image_b64: str,
    api_key: str,
    prompt: str,
    resolution: str,
    out_dir: Path,
) -> Dict:
    audio_b64 = base64.b64encode(Path(entry["audio_file"]).read_bytes()).decode("ascii")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    endpoint = f"{salad_url.rstrip('/')}/render-chunk"
    payload = {
        "chunk_id": entry["chunk_id"],
        "audio_b64": audio_b64,
        "image_b64": image_b64,
        "prompt": prompt,
        "resolution": resolution,
        "return_base64": True,
    }
    resp = requests.post(endpoint, json=payload, headers=headers, timeout=1800)
    resp.raise_for_status()
    data = resp.json()

    out_path = out_dir / f"{entry['chunk_id']}_{entry['role']}.mp4"
    if data.get("video_b64"):
        out_path.write_bytes(base64.b64decode(data["video_b64"]))
    elif data.get("s3_url") and data["s3_url"].startswith("http"):
        r = requests.get(data["s3_url"], timeout=180)
        r.raise_for_status()
        out_path.write_bytes(r.content)
    else:
        raise RuntimeError(f"SaladCloud returned no downloadable video for {entry['chunk_id']}: {data}")

    entry["video_file"] = str(out_path)
    entry["status"] = "completed"
    entry["elapsed_seconds"] = data.get("elapsed_seconds")
    return entry


def stitch_videos(ffmpeg_exe: str, video_paths: List[Path], final_output: Path) -> None:
    concat_file = final_output.parent / "concat_list.txt"
    lines = []
    for p in video_paths:
        escaped = str(p.resolve()).replace("'", "'\\''")
        lines.append(f"file '{escaped}'")
    concat_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    cmd = [
        ffmpeg_exe,
        "-y",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(concat_file),
        "-c",
        "copy",
        str(final_output),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def main() -> int:
    parser = argparse.ArgumentParser(description="Chunk a sermon and test/run LongCat on SaladCloud.")
    parser.add_argument("--audio", required=True, help="Path to sermon audio file (.mp3/.wav)")
    parser.add_argument("--image", required=True, help="Path to preacher portrait image (.jpg/.png)")
    parser.add_argument("--out-dir", default="salad_longcat_test_out", help="Output folder")
    parser.add_argument("--chunk-seconds", type=int, default=30, help="Target length per chunk in seconds")
    parser.add_argument("--resolution", choices=["480p", "720p"], default="480p")
    parser.add_argument("--full-avatar", action="store_true", help="Send 100%% of chunks to LongCat (no B-roll)")
    parser.add_argument("--hourly-rate", type=float, default=0.33, help="SaladCloud RTX 4090 USD/hour")
    parser.add_argument("--salad-url", default="", help="SaladCloud Container Gateway URL")
    parser.add_argument("--api-key", default="", help="Optional WORKER_API_KEY Bearer token")
    parser.add_argument("--workers", type=int, default=1, help="Parallel SaladCloud chunk requests")
    parser.add_argument(
        "--prompt",
        default="A warm, expressive pastor speaking directly to the camera in a softly lit church studio, natural gestures, steady eye contact.",
    )
    parser.add_argument(
        "--scripture-file",
        default="",
        help="Optional JSON file with list of {reference, text} scripture cards for B-roll slots",
    )
    parser.add_argument(
        "--broll-dir",
        default="",
        help="Optional folder of real .mp4/.jpg/.png B-roll clips to rotate through instead of scripture cards",
    )
    parser.add_argument("--dry-run", action="store_true", help="Skip SaladCloud and generate local preview MP4s")
    parser.add_argument("--stitch", action="store_true", help="Concatenate rendered chunks into final_sermon.mp4")
    args = parser.parse_args()

    audio_path = Path(args.audio)
    image_path = Path(args.image)
    out_dir = Path(args.out_dir)
    chunks_dir = out_dir / "audio_chunks"
    clips_dir = out_dir / "video_clips"
    cards_dir = out_dir / "scripture_cards"
    clips_dir.mkdir(parents=True, exist_ok=True)

    if not audio_path.exists():
        print(f"ERROR: Audio file not found: {audio_path}", file=sys.stderr)
        return 1
    if not image_path.exists():
        print(f"ERROR: Image file not found: {image_path}", file=sys.stderr)
        return 1

    if not args.dry_run and not args.salad_url:
        print("INFO: No --salad-url supplied; switching to --dry-run local preview mode.")
        args.dry_run = True

    ffmpeg_exe = resolve_ffmpeg()
    target_w, target_h = _get_target_dimensions(image_path, args.resolution)

    scriptures = DEFAULT_SCRIPTURES
    if args.scripture_file:
        sf = Path(args.scripture_file)
        if sf.exists():
            scriptures = json.loads(sf.read_text(encoding="utf-8"))

    broll_assets: List[Path] = []
    if args.broll_dir:
        bd = Path(args.broll_dir)
        if bd.exists():
            broll_assets = sorted(
                p for p in bd.iterdir() if p.is_file() and p.suffix.lower() in {".mp4", ".mov", ".jpg", ".jpeg", ".png"}
            )

    print(f"[1/4] Splitting {audio_path.name} into ~{args.chunk_seconds}s WAV chunks...")
    chunk_files = split_audio_chunks(ffmpeg_exe, audio_path, chunks_dir, args.chunk_seconds)
    print(f"      Created {len(chunk_files)} chunks (target frame: {target_w}x{target_h}).")

    hybrid = not args.full_avatar
    manifest = build_hybrid_manifest(chunk_files, ffmpeg_exe, hybrid, args.resolution, args.hourly_rate)
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(
        f"[2/4] Plan: {manifest['avatar_duration_seconds']}s LongCat A-roll | "
        f"{manifest['broll_duration_seconds']}s B-roll | "
        f"Est. {manifest['estimated_gpu_hours']} GPU-hrs | "
        f"Est. ${manifest['estimated_cost_usd_with_buffer']:.3f} (incl. 15% buffer)"
    )

    image_b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
    avatar_entries = [e for e in manifest["chunks"] if e["role"] == "avatar"]
    broll_entries = [e for e in manifest["chunks"] if e["role"] == "broll"]

    print(
        f"[3/4] Rendering {len(broll_entries)} B-roll clip(s) "
        f"({'stock assets' if broll_assets else 'broadcast scripture cards'})..."
    )
    if not broll_assets:
        cards_dir.mkdir(parents=True, exist_ok=True)
    for b_idx, entry in enumerate(broll_entries):
        clip_path = clips_dir / f"{entry['chunk_id']}_broll.mp4"
        if broll_assets:
            asset = broll_assets[b_idx % len(broll_assets)]
            is_vid = asset.suffix.lower() in {".mp4", ".mov"}
            render_local_preview_clip(
                ffmpeg_exe, asset, Path(entry["audio_file"]), clip_path, target_w, target_h, is_video_bg=is_vid
            )
            entry["broll_source"] = str(asset)
        else:
            card = scriptures[b_idx % len(scriptures)]
            card_png = cards_dir / f"{entry['chunk_id']}_card.jpg"
            create_scripture_card_image(
                image_path, card_png, card["reference"], card["text"], target_w, target_h
            )
            render_local_preview_clip(
                ffmpeg_exe, card_png, Path(entry["audio_file"]), clip_path, target_w, target_h, is_video_bg=False
            )
            entry["broll_source"] = f"scripture_card:{card['reference']}"
        entry["video_file"] = str(clip_path)
        entry["status"] = "completed_broll"

    if args.dry_run:
        print(f"[3/4] Dry-run rendering {len(avatar_entries)} A-roll preview clip(s) locally...")
        for entry in avatar_entries:
            clip_path = clips_dir / f"{entry['chunk_id']}_avatar.mp4"
            render_local_preview_clip(
                ffmpeg_exe, image_path, Path(entry["audio_file"]), clip_path, target_w, target_h, is_video_bg=False
            )
            entry["video_file"] = str(clip_path)
            entry["status"] = "completed_dry_run"
    else:
        print(f"[3/4] Dispatching {len(avatar_entries)} A-roll chunk(s) to {args.salad_url} ...")
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futures = {
                pool.submit(
                    dispatch_chunk_to_salad,
                    entry,
                    args.salad_url,
                    image_b64,
                    args.api_key,
                    args.prompt,
                    args.resolution,
                    clips_dir,
                ): entry
                for entry in avatar_entries
            }
            for fut in as_completed(futures):
                done = fut.result()
                print(f"      Done: {done['chunk_id']} ({done.get('elapsed_seconds', '?')}s)")

    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    if args.stitch:
        ordered = [Path(e["video_file"]) for e in sorted(manifest["chunks"], key=lambda x: x["index"]) if e["video_file"]]
        final_mp4 = out_dir / "final_sermon_preview.mp4"
        print(f"[4/4] Stitching {len(ordered)} clips into {final_mp4} ...")
        stitch_videos(ffmpeg_exe, ordered, final_mp4)
        print(f"DONE! Output: {final_mp4.resolve()}")
    else:
        print(f"DONE! Manifest saved to {manifest_path.resolve()}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
