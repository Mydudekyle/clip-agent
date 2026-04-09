#!/usr/bin/env python3
"""
Clip Agent — AI-powered podcast/interview highlight extractor
Uses Whisper for transcription and Claude to find self-contained highlight moments,
then cuts clips and generates a Premiere Pro XML sequence.

Usage:
    python3 clip_agent.py <video_file> [--clips 10] [--min-clip 30] [--max-clip 90]
"""

import argparse
import concurrent.futures
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import requests
import whisper


# ─── Caption agent (Clip Department) ──────────────────────────────────────────
# Burns centered captions onto every clip as it is generated.
# Also callable standalone via: python3 clip_agent.py --caption <clip> --text "..."

CAPTION_FONT_FILE  = "/System/Library/Fonts/HelveticaNeue.ttc"
CAPTION_FONT_INDEX = 2      # 2 = Helvetica Neue Bold
CAPTION_FONT_SIZE  = 72     # px — tuned for 1080×1920 vertical output
CAPTION_FONT_COLOR = "white"
CAPTION_BORDER_W   = 5      # black outline px


def _wrap_text(text: str, max_chars: int = 22) -> list[str]:
    """Break text into lines of at most max_chars, splitting on word boundaries."""
    words = text.split()
    lines: list[str] = []
    current: list[str] = []
    length = 0
    for word in words:
        extra = len(word) + (1 if current else 0)
        if length + extra > max_chars:
            if current:
                lines.append(" ".join(current))
            current, length = [word], len(word)
        else:
            current.append(word)
            length += extra
    if current:
        lines.append(" ".join(current))
    return lines or [""]


def _build_caption_filter(hook: str) -> str:
    """Return an ffmpeg drawtext filter string for the given caption."""
    lines = _wrap_text(hook)
    escaped = []
    for line in lines:
        line = line.replace("\\", "\\\\")   # backslash first
        line = line.replace(":", "\\:")      # colon is ffmpeg option separator
        line = line.replace("'", "\\'")      # single-quote in text= value
        escaped.append(line)
    text_val = r"\n".join(escaped)           # ffmpeg newline = literal \n
    n = len(escaped)
    # Center the whole text block; th is per-line height in ffmpeg drawtext
    y_expr = f"(h-th*{n})/2" if n > 1 else "(h-th)/2"
    return (
        f"drawtext="
        f"fontfile={CAPTION_FONT_FILE}:fontindex={CAPTION_FONT_INDEX}:"
        f"text='{text_val}':"
        f"fontsize={CAPTION_FONT_SIZE}:"
        f"fontcolor={CAPTION_FONT_COLOR}:"
        f"borderw={CAPTION_BORDER_W}:"
        f"bordercolor=black@0.85:"
        f"x=(w-tw)/2:"
        f"y={y_expr}"
    )


def burn_captions(clip_path: Path, caption: str) -> Path:
    """Burn captions onto an existing clip. Overwrites the clip in-place."""
    tmp = clip_path.with_suffix(".captioning.mp4")
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(clip_path),
         "-vf", _build_caption_filter(caption),
         "-c:v", "libx264", "-c:a", "copy",
         "-preset", "fast", "-crf", "18",
         str(tmp)],
        check=True, capture_output=True
    )
    tmp.rename(clip_path)
    return clip_path


# ─── Step 1: Extract audio ─────────────────────────────────────────────────────

def extract_audio(video_path: Path, out_path: Path) -> Path:
    print(f"[1/4] Extracting audio from {video_path.name}...")
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(video_path), "-ac", "1", "-ar", "16000", "-vn", str(out_path)],
        check=True, capture_output=True
    )
    return out_path


# ─── Step 2: Transcribe with Whisper (parallel) ────────────────────────────────

def _transcribe_chunk(args: tuple) -> list[dict]:
    """Worker: transcribe one audio chunk and offset its timestamps."""
    chunk_path, offset = args
    model = whisper.load_model("base")
    result = model.transcribe(str(chunk_path), word_timestamps=False)
    return [
        {"start": s["start"] + offset, "end": s["end"] + offset, "text": s["text"].strip()}
        for s in result["segments"]
    ]


def transcribe(audio_path: Path, workers: int = 10) -> list[dict]:
    print(f"[2/4] Transcribing with Whisper ({workers} parallel workers)...")

    # Get total duration
    probe = subprocess.run(
        ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_format", str(audio_path)],
        capture_output=True, text=True, check=True
    )
    duration = float(json.loads(probe.stdout)["format"]["duration"])
    chunk_dur = duration / workers

    # Split audio into N chunks
    chunk_dir = Path(tempfile.mkdtemp())
    chunk_args = []
    for i in range(workers):
        start = i * chunk_dur
        chunk_path = chunk_dir / f"chunk_{i:02d}.wav"
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(audio_path),
             "-ss", str(start), "-t", str(chunk_dur),
             "-ac", "1", "-ar", "16000", str(chunk_path)],
            check=True, capture_output=True
        )
        chunk_args.append((chunk_path, start))

    # Transcribe all chunks in parallel
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as executor:
        results = list(executor.map(_transcribe_chunk, chunk_args))

    # Merge and sort by timestamp
    segments = sorted(
        [seg for chunk in results for seg in chunk],
        key=lambda s: s["start"]
    )
    print(f"      {len(segments)} segments transcribed.")
    return segments


# ─── Step 3: Claude picks self-contained highlights ────────────────────────────

def find_highlights_claude(segments: list[dict], n_clips: int, min_len: float, max_len: float) -> list[dict]:
    print(f"[3/4] Asking Claude to find {n_clips} highlight moments...")

    transcript = "\n".join(f"[{s['start']:.1f}s] {s['text']}" for s in segments)
    total_duration = segments[-1]["end"] if segments else 0

    prompt = f"""You are selecting highlight clips from a podcast transcript for social media.

Transcript (timestamps in seconds):
{transcript}

Find exactly {n_clips} moments that work as standalone clips between {min_len} and {max_len} seconds long.

Requirements for each clip:
- Self-contained: a viewer with zero prior context can follow along
- Starts at a natural sentence boundary — never mid-thought or mid-sentence
- Includes 10–20 seconds of setup/context BEFORE the main point so the viewer understands what's being discussed
- Contains a compelling payoff: a strong opinion, story, revelation, emotion, or surprising insight
- Spread throughout the episode — do not cluster all picks at the start

Return ONLY a valid JSON array, no explanation, no markdown:
[
  {{"start": <float seconds>, "end": <float seconds>, "hook": "<one sentence why this clip works>"}},
  ...
]"""

    response = requests.post("http://localhost:11434/api/chat", json={
        "model": "llama3.2",
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "options": {"temperature": 0}
    })
    response.raise_for_status()

    raw = response.json()["message"]["content"].strip()
    # Strip markdown fences if present
    if "```" in raw:
        raw = raw[raw.index("["):raw.rindex("]") + 1]

    picks = json.loads(raw)

    clips = []
    for p in picks[:n_clips]:
        start = max(0.0, float(p["start"]))
        end = min(total_duration, float(p["end"]))
        # Enforce length bounds
        if end - start < min_len:
            end = min(total_duration, start + min_len)
        if end - start > max_len:
            end = start + max_len
        clips.append({
            "start": start,
            "end": end,
            "hook": p.get("hook", "")
        })

    print(f"      {len(clips)} highlights selected.")
    return clips


# ─── Step 4: Cut clips with ffmpeg ─────────────────────────────────────────────

def extract_clips(video_path: Path, clips: list[dict], out_dir: Path) -> list[Path]:
    print(f"[4/4] Cutting {len(clips)} clips — 9:16 crop + captions...")
    stem = video_path.stem
    output_paths = []

    for i, clip in enumerate(clips, 1):
        out_file = out_dir / f"{stem}_clip{i:02d}.mp4"
        duration = clip["end"] - clip["start"]
        hook = clip.get("hook", "").strip()

        # Crop to 9:16 from center, scale to 1080×1920, then burn caption if present
        vf_parts = ["crop=ih*9/16:ih:(iw-ih*9/16)/2:0", "scale=1080:1920"]
        if hook:
            vf_parts.append(_build_caption_filter(hook))

        subprocess.run(
            ["ffmpeg", "-y",
             "-ss", str(clip["start"]),
             "-i", str(video_path),
             "-t", str(duration),
             "-vf", ",".join(vf_parts),
             "-c:v", "libx264", "-c:a", "aac",
             "-preset", "fast", "-crf", "18",
             str(out_file)],
            check=True, capture_output=True
        )
        label = hook or "(no caption)"
        print(f"      Clip {i:02d}: {clip['start']:.1f}s–{clip['end']:.1f}s | {label[:70]}")
        output_paths.append(out_file)

    return output_paths


# ─── Generate Premiere XML sequence ───────────────────────────────────────────

def generate_premiere_xml(clip_paths: list[Path], clips: list[dict], project_dir: Path):
    print("\n[+] Generating Premiere-ready XML sequence...")

    probe = subprocess.run(
        ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_streams", str(clip_paths[0])],
        capture_output=True, text=True
    )
    info = json.loads(probe.stdout)
    video_stream = next((s for s in info["streams"] if s["codec_type"] == "video"), {})
    width = video_stream.get("width", 1920)
    height = video_stream.get("height", 1080)
    fps_raw = video_stream.get("r_frame_rate", "30/1")
    num, den = map(int, fps_raw.split("/"))
    fps = round(num / den)

    def secs_to_frames(s: float) -> int:
        return int(round(s * fps))

    clip_items = ""
    timeline_offset = 0
    for i, (path, clip) in enumerate(zip(clip_paths, clips)):
        duration_frames = secs_to_frames(clip["end"] - clip["start"])
        name = path.stem
        clip_items += f"""
        <clipitem id="clipitem-{i+1}">
          <name>{name}</name>
          <duration>{duration_frames}</duration>
          <rate><timebase>{fps}</timebase><ntsc>FALSE</ntsc></rate>
          <start>{timeline_offset}</start>
          <end>{timeline_offset + duration_frames}</end>
          <in>0</in>
          <out>{duration_frames}</out>
          <file id="file-{i+1}">
            <name>{path.name}</name>
            <pathurl>file://localhost{path}</pathurl>
            <rate><timebase>{fps}</timebase><ntsc>FALSE</ntsc></rate>
            <duration>{duration_frames}</duration>
            <media>
              <video><duration>{duration_frames}</duration></video>
              <audio><duration>{duration_frames}</duration></audio>
            </media>
          </file>
        </clipitem>"""
        timeline_offset += duration_frames

    xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE xmeml>
<xmeml version="4">
  <sequence>
    <name>AI Clips</name>
    <duration>{timeline_offset}</duration>
    <rate><timebase>{fps}</timebase><ntsc>FALSE</ntsc></rate>
    <media>
      <video>
        <format>
          <samplecharacteristics>
            <rate><timebase>{fps}</timebase><ntsc>FALSE</ntsc></rate>
            <width>{width}</width>
            <height>{height}</height>
          </samplecharacteristics>
        </format>
        <track>{clip_items}
        </track>
      </video>
      <audio>
        <track>{clip_items}
        </track>
      </audio>
    </media>
  </sequence>
</xmeml>"""

    xml_path = project_dir / "AI_Clips_Sequence.xml"
    xml_path.write_text(xml)
    print(f"  XML saved: {xml_path}")
    print(f"  → Double-click to open in Premiere with all clips on the timeline.")
    return xml_path


# ─── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="AI Clip Agent for podcasts/interviews")
    parser.add_argument("video", nargs="?", help="Path to the video file")
    parser.add_argument("--clips", type=int, default=10, help="Number of clips to export (default: 10)")
    parser.add_argument("--min-clip", type=float, default=30.0, help="Minimum clip length in seconds (default: 30)")
    parser.add_argument("--max-clip", type=float, default=90.0, help="Maximum clip length in seconds (default: 90)")
    parser.add_argument("--no-premiere", action="store_true", help="Skip Premiere Pro XML generation")
    parser.add_argument("--caption", metavar="CLIP_PATH", help="Caption mode: burn text onto an existing clip in-place")
    parser.add_argument("--text", metavar="TEXT", help="Caption text to burn in (use with --caption)")
    args = parser.parse_args()

    # ── Caption-only mode (called by the add_captions MCP tool) ────────────────
    if args.caption:
        if not args.text:
            print("Error: --text is required with --caption")
            sys.exit(1)
        clip_path = Path(args.caption).expanduser().resolve()
        if not clip_path.exists():
            print(f"Error: Clip not found: {clip_path}")
            sys.exit(1)
        print(f"[Caption agent] Burning captions onto: {clip_path.name}...")
        burn_captions(clip_path, args.text)
        print(f"Done: {clip_path}")
        sys.exit(0)

    if not args.video:
        print("Error: provide a video file path, or use --caption mode")
        sys.exit(1)

    video_path = Path(args.video).expanduser().resolve()
    if not video_path.exists():
        print(f"Error: File not found: {video_path}")
        sys.exit(1)

    # If video is already inside a "source media" folder, treat the parent as project root
    if video_path.parent.name == "source media":
        project_dir = video_path.parent.parent
    else:
        project_dir = video_path.parent
    source_media_dir = project_dir / "source media"
    source_media_dir.mkdir(parents=True, exist_ok=True)
    edited_clips_dir = project_dir / "edited clips"
    edited_clips_dir.mkdir(parents=True, exist_ok=True)
    premiere_dir = project_dir / "premiere"
    premiere_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n🎬 Clip Agent starting on: {video_path.name}")
    print(f"   Output: {project_dir}\n")

    with tempfile.TemporaryDirectory() as tmpdir:
        audio_path = Path(tmpdir) / "audio.wav"
        extract_audio(video_path, audio_path)
        segments = transcribe(audio_path)

    clips = find_highlights_claude(segments, args.clips, args.min_clip, args.max_clip)

    print(f"\n  Total clips to export: {len(clips)}")
    clip_paths = extract_clips(video_path, clips, edited_clips_dir)

    # Move source video into source media
    dest = source_media_dir / video_path.name
    if not dest.exists():
        video_path.rename(dest)
        print(f"\n  Source video moved to: {dest}")

    # Save manifest
    manifest_path = project_dir / f"{video_path.stem}_manifest.json"
    with open(manifest_path, "w") as f:
        json.dump([{**c, "file": str(clip_paths[i])} for i, c in enumerate(clips)], f, indent=2)
    print(f"  Manifest: {manifest_path}")
    print(f"  Clips: {edited_clips_dir}")

    if not args.no_premiere:
        generate_premiere_xml(clip_paths, clips, premiere_dir)

    print("\n✅ All done!\n")


if __name__ == "__main__":
    main()
