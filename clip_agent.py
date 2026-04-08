#!/usr/bin/env python3
"""
Clip Agent — AI-powered podcast/interview highlight extractor
Combines Whisper transcription + Claude highlight detection + audio energy peaks
then auto-imports clips into Adobe Premiere Pro.

Usage:
    python3 clip_agent.py <video_file> [--min-clip 30] [--max-clip 90] [--top-n 10]
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import anthropic
import librosa
import numpy as np
import soundfile as sf
import whisper


# ─── Config ────────────────────────────────────────────────────────────────────

FOOTAGE_DIR = Path("/Users/guestcomputer/Desktop/Rance Clip footage")
CLIPS_DIR = FOOTAGE_DIR / "Test edit"
CLIPS_DIR.mkdir(parents=True, exist_ok=True)

PREMIERE_PROJECT_DIR = FOOTAGE_DIR / "Test edit"


# ─── Step 1: Extract audio from video ──────────────────────────────────────────

def extract_audio(video_path: Path, out_path: Path) -> Path:
    print(f"[1/5] Extracting audio from {video_path.name}...")
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(video_path), "-ac", "1", "-ar", "16000",
         "-vn", str(out_path)],
        check=True, capture_output=True
    )
    return out_path


# ─── Step 2: Transcribe with Whisper ───────────────────────────────────────────

def transcribe(audio_path: Path) -> list[dict]:
    print("[2/5] Transcribing with Whisper (this may take a few minutes)...")
    model = whisper.load_model("base")
    result = model.transcribe(str(audio_path), word_timestamps=False)
    segments = [
        {"start": s["start"], "end": s["end"], "text": s["text"].strip()}
        for s in result["segments"]
    ]
    print(f"      {len(segments)} segments transcribed.")
    return segments


# ─── Step 3: Claude finds highlight moments ────────────────────────────────────

def find_highlights_claude(segments: list[dict], top_n: int) -> list[dict]:
    print(f"[3/5] Asking Claude to identify top {top_n} highlight moments...")

    transcript_text = "\n".join(
        f"[{s['start']:.1f}s - {s['end']:.1f}s] {s['text']}" for s in segments
    )

    client = anthropic.Anthropic()
    message = client.messages.create(
        model="claude-opus-4-6",
        max_tokens=2048,
        messages=[{
            "role": "user",
            "content": f"""You are a social media clip editor. Analyze this podcast/interview transcript and identify the {top_n} best moments for short-form social media clips.

Look for:
- Surprising insights or counterintuitive statements
- Emotional peaks (excitement, laughter, strong opinions)
- Quotable one-liners or strong soundbites
- Story climaxes or reveals
- Moments of clear value (tips, lessons, advice)

Transcript:
{transcript_text}

Respond ONLY with valid JSON — an array of objects, no other text:
[
  {{
    "start": <start_seconds_float>,
    "end": <end_seconds_float>,
    "reason": "<why this is a great clip>",
    "hook": "<suggested caption or opening line for the clip>"
  }}
]

Make each clip 20–90 seconds. Include padding around key moments."""
        }]
    )

    raw = message.content[0].text.strip()
    # Strip markdown code fences if present
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
    highlights = json.loads(raw.strip())
    print(f"      Claude identified {len(highlights)} highlights.")
    return highlights


# ─── Step 4: Detect energy peaks with librosa ──────────────────────────────────

def find_energy_peaks(audio_path: Path, duration: float) -> list[dict]:
    print("[4/5] Detecting audio energy peaks...")
    y, sr = librosa.load(str(audio_path), sr=16000, mono=True)

    # RMS energy over 1-second frames
    frame_length = sr  # 1 second
    hop_length = sr // 2  # 0.5 second hops
    rms = librosa.feature.rms(y=y, frame_length=frame_length, hop_length=hop_length)[0]

    # Normalize
    rms_norm = (rms - rms.mean()) / (rms.std() + 1e-8)

    # Find frames significantly above average
    threshold = 1.5
    peak_frames = np.where(rms_norm > threshold)[0]

    # Cluster nearby frames into windows
    peaks = []
    if len(peak_frames) == 0:
        return peaks

    cluster_start = peak_frames[0]
    prev = peak_frames[0]

    for f in peak_frames[1:]:
        if f - prev > 10:  # gap > 5 seconds
            t = librosa.frames_to_time(cluster_start, sr=sr, hop_length=hop_length)
            peaks.append({
                "start": max(0.0, float(t) - 5),
                "end": min(duration, float(t) + 25),
                "reason": "High audio energy / vocal emphasis",
                "hook": None
            })
            cluster_start = f
        prev = f

    # Add last cluster
    t = librosa.frames_to_time(cluster_start, sr=sr, hop_length=hop_length)
    peaks.append({
        "start": max(0.0, float(t) - 5),
        "end": min(duration, float(t) + 25),
        "reason": "High audio energy / vocal emphasis",
        "hook": None
    })

    print(f"      Found {len(peaks)} energy peaks.")
    return peaks


# ─── Merge & deduplicate clips ─────────────────────────────────────────────────

def merge_clips(claude_clips: list[dict], energy_clips: list[dict],
                min_len: float, max_len: float) -> list[dict]:
    all_clips = claude_clips + energy_clips
    all_clips.sort(key=lambda c: c["start"])

    merged = []
    for clip in all_clips:
        duration = clip["end"] - clip["start"]
        if duration < min_len:
            clip["end"] = clip["start"] + min_len
        if duration > max_len:
            clip["end"] = clip["start"] + max_len

        # Skip if overlaps significantly with last merged clip
        if merged and clip["start"] < merged[-1]["end"] - 5:
            # Keep the one with a hook (Claude's)
            if clip.get("hook") and not merged[-1].get("hook"):
                merged[-1] = clip
            continue
        merged.append(clip)

    return merged


# ─── Step 5: Extract clips with ffmpeg ─────────────────────────────────────────

def extract_clips(video_path: Path, clips: list[dict], out_dir: Path) -> list[Path]:
    print(f"[5/5] Cutting {len(clips)} clips with ffmpeg...")
    stem = video_path.stem
    output_paths = []

    for i, clip in enumerate(clips, 1):
        out_file = out_dir / f"{stem}_clip{i:02d}.mp4"
        duration = clip["end"] - clip["start"]
        subprocess.run(
            ["ffmpeg", "-y",
             "-ss", str(clip["start"]),
             "-i", str(video_path),
             "-t", str(duration),
             "-c:v", "libx264", "-c:a", "aac",
             "-preset", "fast", "-crf", "18",
             str(out_file)],
            check=True, capture_output=True
        )
        label = clip.get("hook") or clip.get("reason") or ""
        print(f"      Clip {i:02d}: {clip['start']:.1f}s–{clip['end']:.1f}s | {label[:60]}")
        output_paths.append(out_file)

    return output_paths


# ─── Import into Premiere Pro via ExtendScript ─────────────────────────────────

def import_to_premiere(clip_paths: list[Path], project_dir: Path):
    print("\n[+] Importing clips into Adobe Premiere Pro...")
    paths_json = json.dumps([str(p) for p in clip_paths])
    project_path = str(project_dir / "Rance Clips.prproj")

    # Write a temp JSX with the paths baked in
    jsx_content = f"""
var filePaths = {paths_json};
var projectPath = "{project_path}";

// Open existing project or create new one
var proj = app.project;
if (!proj || proj.path !== projectPath) {{
    var projFile = new File(projectPath);
    if (projFile.exists) {{
        app.openDocument(projectPath);
    }} else {{
        app.newProject(projectPath);
    }}
    proj = app.project;
}}

var binName = "AI Clips";
var bin = proj.rootItem.createBin(binName);
for (var i = 0; i < filePaths.length; i++) {{
    var f = new File(filePaths[i]);
    if (f.exists) {{
        proj.importFiles([filePaths[i]], false, bin, false);
    }}
}}
proj.save();
alert("Imported " + filePaths.length + " clips into \\'AI Clips\\' bin.\\nProject saved to: " + projectPath);
"""
    jsx_path = Path(tempfile.mktemp(suffix=".jsx"))
    jsx_path.write_text(jsx_content)

    result = subprocess.run(
        ["osascript", "-e",
         f'tell application "Adobe Premiere Pro" to do script "{jsx_path}" language javascript'],
        capture_output=True, text=True
    )

    jsx_path.unlink(missing_ok=True)

    if result.returncode != 0:
        print(f"  Warning: Could not auto-import into Premiere. Error: {result.stderr.strip()}")
        print(f"  Clips are saved to: {CLIPS_DIR}")
        print(f"  Drag them manually into Premiere from that folder.")
    else:
        print("  Done! Check the 'AI Clips' bin in your Premiere project.")


# ─── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="AI Clip Agent for podcasts/interviews")
    parser.add_argument("video", help="Path to the video file")
    parser.add_argument("--min-clip", type=float, default=25.0, help="Minimum clip length in seconds (default: 25)")
    parser.add_argument("--max-clip", type=float, default=90.0, help="Maximum clip length in seconds (default: 90)")
    parser.add_argument("--top-n", type=int, default=10, help="Number of Claude highlights to find (default: 10)")
    parser.add_argument("--no-premiere", action="store_true", help="Skip Premiere Pro import")
    args = parser.parse_args()

    video_path = Path(args.video).expanduser().resolve()
    if not video_path.exists():
        print(f"Error: File not found: {video_path}")
        sys.exit(1)

    print(f"\n🎬 Clip Agent starting on: {video_path.name}\n")

    with tempfile.TemporaryDirectory() as tmpdir:
        audio_path = Path(tmpdir) / "audio.wav"

        # Get video duration
        probe = subprocess.run(
            ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_format", str(video_path)],
            capture_output=True, text=True, check=True
        )
        duration = float(json.loads(probe.stdout)["format"]["duration"])

        extract_audio(video_path, audio_path)
        segments = transcribe(audio_path)
        claude_clips = find_highlights_claude(segments, args.top_n)
        energy_clips = find_energy_peaks(audio_path, duration)
        clips = merge_clips(claude_clips, energy_clips, args.min_clip, args.max_clip)

        print(f"\n  Total clips to export: {len(clips)}")
        clip_paths = extract_clips(video_path, clips, CLIPS_DIR)

    # Save clip manifest
    manifest_path = PREMIERE_PROJECT_DIR / f"{video_path.stem}_manifest.json"
    with open(manifest_path, "w") as f:
        json.dump([
            {**c, "file": str(clip_paths[i])}
            for i, c in enumerate(clips)
        ], f, indent=2)
    print(f"\n  Manifest saved: {manifest_path}")
    print(f"  Clips saved to: {CLIPS_DIR}")

    if not args.no_premiere:
        import_to_premiere(clip_paths, PREMIERE_PROJECT_DIR)

    print("\n✅ All done!\n")


if __name__ == "__main__":
    main()
