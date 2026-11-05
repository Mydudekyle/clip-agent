#!/usr/bin/env python3
"""
Vertical (9:16) clips from a single edited/wide podcast export where BOTH
people are main.

Per clip:
  1. Tighten: drop silent gaps longer than --max-gap (keeps a little padding).
  2. Shot detection on a 720p proxy of the clip range.
  3. Per shot layout:
       - one face (close-up)            -> single 9:16 crop centered on that face
       - two faces too far apart (wide) -> split screen: left person on top,
                                           right person on bottom, each face centered
  4. Render pieces without audio, concat, then mux audio cut from the export
     with the exact same (frame-snapped) ranges so A/V never drifts.

Usage:
  build_vertical_split.py SOURCE CLIPS.json OUT_DIR
CLIPS.json: [{"name": "01 - Topic", "start": 123.4, "end": 180.2}, ...]
"""

import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).parent))
from reframe import detect_shot_cuts  # noqa: E402

_YUNET_MODEL = Path(__file__).parent / "models" / "face_detection_yunet_2023mar.onnx"
_detector = cv2.FaceDetectorYN_create(str(_YUNET_MODEL), "", (320, 320), score_threshold=0.7)

FPS = 24000 / 1001
OUT_W, OUT_H = 1080, 1920
# Split-screen layout: shorter top panel,
# taller bottom panel so the bottom person's head sits high in frame.
SPLIT_TOP = 818
FACE_Y_TOP = 0.50   # face center as a fraction of the top panel's height
FACE_Y_BOT = 0.30   # ...and of the bottom panel's height
BOT_CENTER_ON_EYE = True  # bottom panel: anchor framing on the person's right eye
BOT_EYE_X = 0.55          # ...placed at this fraction of the panel width (0.5 = dead center)
PROXY_W = 1280


def snap(t):
    """Snap a time to the nearest frame boundary."""
    return round(t * FPS) / FPS


def run(cmd):
    subprocess.run(cmd, check=True, capture_output=True)


def probe_size(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True).stdout.strip()
    w, h = out.split(",")
    return int(w), int(h)


# ---------------------------------------------------------------- gaps

_SIL_START = re.compile(r"silence_start: ([\d.]+)")
_SIL_END = re.compile(r"silence_end: ([\d.]+)")


def keep_ranges(source, start, end, max_gap, pad, noise_db):
    """Speech ranges inside [start, end] with gaps > max_gap squeezed out."""
    res = subprocess.run(
        ["ffmpeg", "-ss", f"{start}", "-t", f"{end - start}", "-i", str(source),
         "-vn", "-af", f"silencedetect=noise={noise_db}dB:d={max_gap}", "-f", "null", "-"],
        capture_output=True, text=True)
    starts = [float(x) + start for x in _SIL_START.findall(res.stderr)]
    ends = [float(x) + start for x in _SIL_END.findall(res.stderr)]
    if len(ends) < len(starts):
        ends.append(end)

    ranges, cur = [], start
    for s, e in zip(starts, ends):
        cut_from, cut_to = s + pad, e - pad
        if cut_to - cut_from <= 0:
            continue
        if cut_from > cur:
            ranges.append((cur, cut_from))
        cur = max(cur, cut_to)
    if end > cur:
        ranges.append((cur, end))
    return [(snap(a), snap(b)) for a, b in ranges if b - a >= 0.25]


# ---------------------------------------------------------------- layout

def faces_in(frame):
    h, w = frame.shape[:2]
    _detector.setInputSize((w, h))
    _, res = _detector.detect(frame)
    if res is None:
        return []
    # x, y, w, h, then YuNet's right-eye point (the subject's right eye = screen-left)
    return [tuple(r[0:6]) for r in res]


def shot_layout(proxy, seg_start, seg_end, scale, src_w, src_h):
    """Return ('single', cx, cy, fh) or ('split', faceL, faceR) in source px."""
    cap = cv2.VideoCapture(str(proxy))
    span = seg_end - seg_start
    pad = min(0.15 * span, 0.3)
    samples = [seg_start + pad + (span - 2 * pad) * i / 4 for i in range(5)]
    singles, pairs = [], []
    for t in samples:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, frame = cap.read()
        if not ok:
            continue
        faces = sorted(faces_in(frame), key=lambda f: f[2] * f[3], reverse=True)
        # ignore small faces (posters, photos on the shelf) relative to the biggest
        if faces:
            big = faces[0][2] * faces[0][3]
            faces = [f for f in faces if f[2] * f[3] >= 0.35 * big][:2]
        faces = [tuple(v * scale for v in f) for f in faces]
        if len(faces) == 2:
            pairs.append(sorted(faces, key=lambda f: f[0]))
        elif len(faces) == 1:
            singles.append(faces[0])
    cap.release()

    crop_w = src_h * 9 / 16
    if len(pairs) >= len(singles) and pairs:
        pairs.sort(key=lambda p: p[0][0])
        l, r = pairs[len(pairs) // 2]
        if (r[0] + r[2]) - l[0] > crop_w * 0.9:
            return ("split", l, r)
        cx = (l[0] + r[0] + r[2]) / 2
        return ("single", cx, (l[1] + r[1]) / 2 + l[3] / 2, max(l[3], r[3]))
    if singles:
        singles.sort(key=lambda f: f[0])
        f = singles[len(singles) // 2]
        return ("single", f[0] + f[2] / 2, f[1] + f[3] / 2, f[3])
    return ("single", src_w / 2, src_h / 2, src_h / 4)


def clamp(v, lo, hi):
    return max(lo, min(v, hi))


def face_box(face, box_w, box_h, src_w, src_h, face_y=0.42, center_eye=False):
    """Crop box of aspect box_w:box_h around a face; face center lands at face_y of the height."""
    x, y, fw, fh = face[:4]
    # crop height scales with the panel height so faces come out the same size in
    # both panels (and in single shots): face ~= 1/4.2 of a 1102px panel
    h = clamp(fh * 4.2 * box_h / (OUT_H - SPLIT_TOP), 400, src_h)
    w = h * box_w / box_h
    if w > src_w:
        w, h = src_w, src_w * box_h / box_w
    cx, cy = x + fw / 2, y + fh / 2
    if center_eye and len(face) >= 6:
        left = clamp(face[4] - w * BOT_EYE_X, 0, src_w - w)
    else:
        left = clamp(cx - w / 2, 0, src_w - w)
    top = clamp(cy - h * face_y, 0, src_h - h)
    return int(w) // 2 * 2, int(h) // 2 * 2, int(left), int(top)


def filter_for(layout, src_w, src_h):
    if layout[0] == "single":
        _, cx, _, _ = layout
        cw = int(src_h * 9 / 16) // 2 * 2
        left = int(clamp(cx - cw / 2, 0, src_w - cw))
        return (f"[0:v]crop={cw}:{src_h}:{left}:0,scale={OUT_W}:{OUT_H}:flags=lanczos,"
                f"setsar=1[v]")
    _, l, r = layout
    top_h, bot_h = SPLIT_TOP, OUT_H - SPLIT_TOP
    tw, th, tx, ty = face_box(l, OUT_W, top_h, src_w, src_h, FACE_Y_TOP)
    bw, bh, bx, by = face_box(r, OUT_W, bot_h, src_w, src_h, FACE_Y_BOT, BOT_CENTER_ON_EYE)
    return (f"[0:v]split[a][b];"
            f"[a]crop={tw}:{th}:{tx}:{ty},scale={OUT_W}:{top_h}:flags=lanczos[top];"
            f"[b]crop={bw}:{bh}:{bx}:{by},scale={OUT_W}:{bot_h}:flags=lanczos[bot];"
            f"[top][bot]vstack,setsar=1[v]")


# ---------------------------------------------------------------- cuts

def frame_sig(frame, scale, src_w, src_h):
    """Coarse framing signature: 'split', or 'single' + which side of frame."""
    faces = sorted(faces_in(frame), key=lambda f: f[2] * f[3], reverse=True)
    if not faces:
        return None
    big = faces[0][2] * faces[0][3]
    faces = sorted([f for f in faces if f[2] * f[3] >= 0.35 * big][:2], key=lambda f: f[0])
    if len(faces) == 2 and ((faces[1][0] + faces[1][2]) - faces[0][0]) * scale > src_h * 9 / 16 * 0.9:
        return ("split",)
    cx = (faces[0][0] + faces[0][2] / 2) * scale
    return ("single", round(cx / src_w * 4))  # quarter-of-frame bucket


def find_cuts(proxy, duration, src_w, src_h):
    """
    Hard cuts, belt and braces:
      1. ffmpeg scene score >= 0.2 (this show's wide<->close cuts score ~0.36,
         under reframe.py's 0.4 default, so it misses them)
      2. per-frame pixel-difference spikes vs. their neighbourhood
      3. framing check: sample faces every 0.5s; if the framing changes inside
         a "shot" a cut was missed -> split at the biggest frame diff there.
    Returns cut times relative to the proxy start.
    """
    cuts = set(round(c * FPS) for c in detect_shot_cuts(proxy, duration, scene_threshold=0.2))

    # read sequentially: CAP_PROP_POS_FRAMES seeking drifts ~4% on these
    # proxies, which made the framing check compare the wrong frames
    scale = src_w / PROXY_W
    step = int(FPS / 2)
    cap = cv2.VideoCapture(str(proxy))
    diffs, prev, sigs, idx = [0.0], None, [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % step == 0:
            sigs.append((idx, frame_sig(frame, scale, src_w, src_h)))
        idx += 1
        g = cv2.cvtColor(cv2.resize(frame, (160, 90)), cv2.COLOR_BGR2GRAY).astype("float32")
        if prev is not None:
            diffs.append(float(abs(g - prev).mean()))
        prev = g
    cap.release()

    n = len(diffs)
    for i in range(1, n):
        nb = sorted(diffs[max(1, i - 12):i] + diffs[i + 1:i + 13])
        med = nb[len(nb) // 2] if nb else 0
        if diffs[i] > 12 and diffs[i] > 5 * max(med, 1.0):
            cuts.add(i)

    # merge triggers within 0.5s of each other, keep the biggest diff
    merged = []
    for c in sorted(cuts):
        if merged and c - merged[-1] < FPS * 0.5:
            if diffs[min(c, n - 1)] > diffs[min(merged[-1], n - 1)]:
                merged[-1] = c
        else:
            merged.append(c)

    # framing consistency check
    added = []
    bounds = [0] + merged + [n]
    for a, b in zip(bounds[:-1], bounds[1:]):
        inside = [(i, s) for i, s in sigs if a + 3 <= i <= b - 3 and s is not None]
        # a change only counts if it holds for the next sample too (one missed
        # face detection in a wide shot shouldn't look like a cut)
        for (i0, s0), (i1, s1), (_, s2) in zip(inside, inside[1:], inside[2:]):
            if s0 != s1 and s1 == s2:
                j = max(range(i0 + 1, i1 + 1), key=lambda k: diffs[k])
                # only trust it if that frame is actually a jump, not a head turn
                if diffs[j] > 8:
                    added.append(j)
                    print(f"   ! missed cut recovered at {j / FPS:.2f}s ({s0} -> {s1})")
                else:
                    print(f"   ? framing changed {i0 / FPS:.1f}-{i1 / FPS:.1f}s without a hard cut "
                          f"({s0} -> {s1}) - check this spot")
    return sorted(c / FPS for c in set(merged + added) if 0 < c < n)


# ---------------------------------------------------------------- build

def build_clip(source, clip, out_dir, args):
    name, start, end = clip["name"], snap(clip["start"]), snap(clip["end"])
    src_w, src_h = probe_size(source)
    scale = src_w / PROXY_W
    print(f"\n== {name}  ({start:.1f}-{end:.1f})")

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        proxy = td / "proxy.mp4"
        run(["ffmpeg", "-y", "-ss", f"{start}", "-t", f"{end - start}", "-i", str(source),
             "-an", "-vf", f"scale={PROXY_W}:-2", "-c:v", "libx264", "-preset", "ultrafast",
             "-crf", "23", str(proxy)])

        proxy_start = start
        cuts = [snap(c + start) for c in find_cuts(proxy, end - start, src_w, src_h)]
        # a cut right at either edge leaves a stray frame or two of the
        # neighbouring shot -- move the clip edge onto the cut instead
        if cuts and cuts[0] - start < 0.5:
            start = cuts.pop(0)
        if cuts and end - cuts[-1] < 0.5:
            end = cuts.pop()
        shots = list(zip([start] + cuts, cuts + [end]))
        layouts = [(a, b, shot_layout(proxy, a - proxy_start, b - proxy_start, scale, src_w, src_h))
                   for a, b in shots]
        print("   shots:", [(round(a - start, 1), l[0]) for a, b, l in layouts])

        keeps = keep_ranges(source, start, end, args["max_gap"], args["pad"], args["noise_db"])
        kept = sum(b - a for a, b in keeps)
        print(f"   tightened {end - start:.1f}s -> {kept:.1f}s ({len(keeps)} ranges)")

        # pieces = keep ranges intersected with shots
        pieces = []
        for ka, kb in keeps:
            for sa, sb, lay in layouts:
                a, b = max(ka, sa), min(kb, sb)
                if b - a >= 1 / FPS:
                    pieces.append((a, b, lay))

        listfile = td / "list.txt"
        with open(listfile, "w") as lf:
            for i, (a, b, lay) in enumerate(pieces):
                nframes = round((b - a) * FPS)
                p = td / f"p{i:03d}.mov"
                run(["ffmpeg", "-y", "-ss", f"{a:.6f}", "-i", str(source),
                     "-filter_complex", filter_for(lay, src_w, src_h), "-map", "[v]",
                     "-frames:v", str(nframes), "-r", "24000/1001",
                     "-c:v", "prores_ks", "-profile:v", "2", "-an", str(p)])
                lf.write(f"file '{p}'\n")

        video = td / "video.mov"
        run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(listfile),
             "-c", "copy", str(video)])

        # audio: same frame-snapped ranges as the video pieces; 10ms fades
        # at each join so the gap cuts don't click
        base = max(start - 1, 0)
        segs = []
        for i, (a, b, _) in enumerate(pieces):
            d = round((b - a) * FPS) / FPS
            segs.append(f"[0:a]atrim={a - base:.6f}:{a - base + d:.6f},asetpts=PTS-STARTPTS,"
                        f"afade=t=in:d=0.01,afade=t=out:st={d - 0.01:.4f}:d=0.01[a{i}];")
        alabels = "".join(f"[a{i}]" for i in range(len(pieces)))
        afilter = "".join(segs) + f"{alabels}concat=n={len(pieces)}:v=0:a=1[aout]"
        audio = td / "audio.m4a"
        run(["ffmpeg", "-y", "-ss", f"{base:.6f}", "-i", str(source), "-vn",
             "-filter_complex", afilter, "-map", "[aout]",
             "-c:a", "aac", "-b:a", "256k", str(audio)])

        out = Path(out_dir) / f"{name}.mp4"
        run(["ffmpeg", "-y", "-i", str(video), "-i", str(audio), "-map", "0:v", "-map", "1:a",
             "-c:v", "libx264", "-preset", "slow", "-crf", "17", "-pix_fmt", "yuv420p",
             # keep the export's Rec.709 tags, or QuickTime guesses and the grade looks off
             "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
             "-color_range", "tv",
             "-c:a", "copy", "-movflags", "+faststart", "-shortest", str(out)])
        print("   ->", out)


def main():
    source, clips_json, out_dir = sys.argv[1:4]
    args = {"max_gap": 0.45, "pad": 0.12, "noise_db": -35}
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    clips = json.loads(Path(clips_json).read_text())
    only = set(sys.argv[4:])
    for clip in clips:
        if only and clip["name"].split(" ")[0] not in only:
            continue
        build_clip(source, clip, out_dir, args)


if __name__ == "__main__":
    main()
