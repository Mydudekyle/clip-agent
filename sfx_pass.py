#!/usr/bin/env python3
"""
Sound design + subtle camera moves for a finished (captioned) vertical clip.
All SFX are synthesized here (no sample library needed).

usage: /usr/bin/python3 sfx_pass.py IN.mp4 CUES.json OUT.mp4

CUES.json:
{
  "whoosh": [2.29, 11.47],            # shot changes; whoosh peaks on the cut
  "impact": [{"t": 0.0, "size": 1.0}], # boom/hit; size 0..1
  "riser":  [{"from": 28.8, "to": 30.76, "size": 1.0}],   # ends on an impact time
  "drone":  {"level_db": -30, "until": 30.76},          # tension bed, ducked under voice
  "zoom":   [{"t": 0.0, "kind": "pullback", "amt": 0.06},
             {"t": 13.85, "kind": "punch", "amt": 0.035, "until": 14.76},
             {"t": 30.76, "kind": "punch", "amt": 0.07, "shake": true}],
  "push":   [[11.47, 14.76], [27.07, 32.1]],            # slow push-in during these spans
  "sfx_db": 0                                           # overall SFX trim
}
"""
import json
import subprocess
import sys

import cv2
import numpy as np

SR = 48000
W, H = 1080, 1920
RNG = np.random.default_rng(11)


# ---------------------------------------------------------------- dsp helpers
def db(x):
    return 10 ** (x / 20)


def onepole_lp(x, fc):
    """One-pole lowpass; fc may be an array (time-varying)."""
    fc = np.broadcast_to(np.asarray(fc, dtype=np.float64), x.shape)
    a = np.exp(-2 * np.pi * fc / SR)
    y = np.empty_like(x)
    s = 0.0
    for i in range(len(x)):
        s = (1 - a[i]) * x[i] + a[i] * s
        y[i] = s
    return y


def svf_bandpass(x, fc, q=2.0):
    """Chamberlin state-variable bandpass with time-varying cutoff."""
    fc = np.broadcast_to(np.asarray(fc, dtype=np.float64), x.shape)
    f = 2 * np.sin(np.pi * np.clip(fc, 20, SR / 6) / SR)
    damp = 1 / q
    low = band = 0.0
    y = np.empty_like(x)
    for i in range(len(x)):
        high = x[i] - low - damp * band
        band += f[i] * high
        low += f[i] * band
        y[i] = band
    return y


def reverb(x, secs=1.2, mix=0.35, bright=4000):
    n = int(secs * SR)
    t = np.arange(n) / SR
    ir = RNG.normal(0, 1, n) * np.exp(-t * 6.9 / secs)
    ir = onepole_lp(ir, bright)
    ir /= np.sqrt((ir ** 2).sum())
    L = len(x) + n
    nfft = 1 << (L - 1).bit_length()
    wet = np.fft.irfft(np.fft.rfft(x, nfft) * np.fft.rfft(ir, nfft), nfft)[:L]
    out = np.zeros(len(x) + n)
    out[: len(x)] += x * (1 - mix)
    out += wet[: len(out)] * mix
    return out


def norm(x, peak_db=-1.0):
    return x / (np.abs(x).max() + 1e-9) * db(peak_db)


def stereo(x, pan=0.0):
    """pan -1..1 (scalar or array) -> (n,2) equal-power."""
    p = (np.asarray(pan) + 1) * np.pi / 4
    return np.stack([x * np.cos(p), x * np.sin(p)], axis=1)


# ---------------------------------------------------------------- sound makers
def make_impact(size=1.0):
    dur = 2.5
    t = np.arange(int(dur * SR)) / SR
    # sub boom: pitch drop 120 -> 38 Hz
    f = 38 + 82 * np.exp(-t * 9)
    sub = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * (2.2 / max(size, 0.3)))
    sub = np.tanh(sub * 1.8)
    # transient click/crack
    n = RNG.normal(0, 1, len(t))
    crack = (n - onepole_lp(n, 1500)) * np.exp(-t * 60)
    # body: low-mid noise thump
    body = onepole_lp(n, 400) * np.exp(-t * 12) * 3
    x = sub * 1.0 + crack * 0.5 + body * 0.6
    x = reverb(x, secs=1.6, mix=0.25, bright=2500)
    return stereo(norm(x, -1.0) * (0.55 + 0.45 * size))


def make_whoosh(peak=0.42, dur=0.75, direction=1):
    t = np.arange(int(dur * SR)) / SR
    n = RNG.normal(0, 1, len(t))
    u = t / peak
    env = np.where(t < peak, u ** 2.2, np.exp(-(t - peak) * 14))
    fc = np.where(t < peak, 350 + 2600 * u ** 1.5, 2950 * np.exp(-(t - peak) * 5) + 500)
    x = svf_bandpass(n, fc, q=1.6) * env
    x += svf_bandpass(n, fc * 0.45, q=3) * env * 0.5  # low body
    pan = np.clip(-0.7 + 1.4 * t / dur, -0.7, 0.7) * direction
    return stereo(norm(x, -3.0), pan)


def _sweep(n, t, peak, lo, hi, end, q):
    u = t / peak
    fc = np.where(t < peak, lo + (hi - lo) * np.clip(u, 0, 1) ** 1.5,
                  end + (hi - end) * np.exp(-(t - peak) * 6))
    return svf_bandpass(n, fc, q=q)


def make_whoosh_kind(kind, direction=1):
    """Different whoosh characters. Returns (stereo sound, seconds from start to the peak)."""
    if kind == "light":  # quick airy swish, high band, wide fast pan
        dur, peak = 0.5, 0.30
        t = np.arange(int(dur * SR)) / SR
        n = RNG.normal(0, 1, len(t))
        env = np.where(t < peak, (t / peak) ** 2.5, np.exp(-(t - peak) * 22))
        x = _sweep(n, t, peak, 1500, 7500, 3000, 1.1) * env
        x += (n - onepole_lp(n, 6000)) * env * 0.35
        pan = np.clip(-0.85 + 1.7 * t / dur, -0.85, 0.85) * direction
        return stereo(norm(x, -3) * db(-3), pan), peak
    if kind == "medium":  # mid sweep with blade flutter
        dur, peak = 0.75, 0.45
        t = np.arange(int(dur * SR)) / SR
        n = RNG.normal(0, 1, len(t))
        env = np.where(t < peak, (t / peak) ** 2.2, np.exp(-(t - peak) * 13))
        flutter = 1 - 0.35 * (0.5 + 0.5 * np.sin(2 * np.pi * np.cumsum(10 + 16 * env) / SR))
        x = (_sweep(n, t, peak, 300, 2600, 900, 1.6) + 0.5 * _sweep(n, t, peak, 140, 1100, 400, 3)) * env * flutter
        x = onepole_lp(onepole_lp(x, 3200), 3200)  # keep it in the middle register
        pan = np.clip(-0.7 + 1.4 * t / dur, -0.7, 0.7) * direction
        return stereo(norm(x, -3), pan), peak
    if kind == "deep":  # low rumble pass-by with doppler tone, narrow
        dur, peak = 1.15, 0.72
        t = np.arange(int(dur * SR)) / SR
        n = RNG.normal(0, 1, len(t))
        env = np.where(t < peak, (t / peak) ** 2.0, np.exp(-(t - peak) * 7))
        rum = onepole_lp(_sweep(n, t, peak, 70, 650, 140, 1.3), 900)
        f = np.where(t < peak, 70 + 50 * (t / peak), 120 * np.exp(-(t - peak) * 3) + 45)
        tone = np.sin(2 * np.pi * np.cumsum(f) / SR)
        x = (rum * 1.0 + tone * 0.6 * env) * env
        x = np.tanh(norm(x, -1) * 1.6)
        pan = np.clip(-0.25 + 0.5 * t / dur, -0.25, 0.25) * direction
        return stereo(norm(x, -2), pan), peak
    if kind == "whip":  # sharp crack that falls in pitch, snaps to one side
        dur, peak = 0.6, 0.16
        t = np.arange(int(dur * SR)) / SR
        n = RNG.normal(0, 1, len(t))
        env = np.where(t < peak, (t / peak) ** 3, np.exp(-(t - peak) * 16))
        fc = np.where(t < peak, 2500 + 5500 * (t / peak), 8000 * np.exp(-(t - peak) * 11) + 500)
        x = svf_bandpass(n, fc, q=4.0) * env
        x = reverb(x, secs=0.5, mix=0.2, bright=6000)[: len(t)]
        pan = np.clip(0.0 + 1.6 * np.maximum(t - peak * 0.5, 0) / dur, 0, 0.9) * direction
        return stereo(norm(x, -3) * db(-2), pan), peak
    if kind == "reverse":  # reverse swell sucked into the cut, dead stop
        dur = 0.85
        t = np.arange(int(dur * SR)) / SR
        n = RNG.normal(0, 1, len(t))
        burst = svf_bandpass(n, 1800, q=0.9) * np.exp(-t * 5)
        x = reverb(burst, secs=0.8, mix=0.6, bright=7000)[: len(t)][::-1]
        x[-int(0.003 * SR):] *= np.linspace(1, 0, int(0.003 * SR))
        pan = np.clip(0.6 - 0.6 * t / dur, 0, 0.6) * direction
        return stereo(norm(x, -3) * db(-1), pan), dur
    raise ValueError(kind)


WHOOSH_ROTATION = ["light", "medium", "deep", "whip", "reverse"]


def make_riser(length, size=1.0):
    t = np.arange(int(length * SR)) / SR
    u = t / length
    n = RNG.normal(0, 1, len(t))
    # noise sweep up
    swp = svf_bandpass(n, 200 + 7000 * u ** 2.2, q=1.2)
    # tonal sweep with vibrato speeding up
    f = 180 * 2 ** (2.6 * u)
    vib = 1 + 0.012 * np.sin(2 * np.pi * np.cumsum(3 + 14 * u) / SR)
    tone = np.sin(2 * np.pi * np.cumsum(f * vib) / SR) + 0.4 * np.sin(2 * np.pi * np.cumsum(f * 1.5 * vib) / SR)
    # reverse-cymbal style air on top
    air = (n - onepole_lp(n, 5000)) * u ** 4
    env = u ** 2.4
    x = (swp * 1.0 + tone * 0.25 + air * 0.6) * env
    x[-int(0.004 * SR):] *= np.linspace(1, 0, int(0.004 * SR))  # cut dead on the hit
    return stereo(norm(x, -2.0) * (0.6 + 0.4 * size))


def make_drone(length):
    t = np.arange(int(length * SR)) / SR
    lfo = 0.75 + 0.25 * np.sin(2 * np.pi * 0.18 * t)
    x = (np.sin(2 * np.pi * 55 * t) + 0.6 * np.sin(2 * np.pi * 82.41 * t + 1)
         + 0.25 * np.sin(2 * np.pi * 110.3 * t))
    n = onepole_lp(RNG.normal(0, 1, len(t)), 300) * 0.8
    x = (x + n) * lfo
    # slow heartbeat-ish pulse, very soft
    beat = np.zeros_like(t)
    for bt in np.arange(0.3, length, 0.92):
        i = int(bt * SR)
        k = np.arange(min(int(0.25 * SR), len(t) - i)) / SR
        beat[i:i + len(k)] += np.sin(2 * np.pi * 48 * k) * np.exp(-k * 18)
    x = x + beat * 1.2
    fade = np.minimum(1, np.minimum(t / 1.0, (length - t) / 0.08))
    return stereo(norm(x * fade, -1.0))


def add(bus, snd, at):
    i = int(round(at * SR))
    if i < 0:
        snd, i = snd[-i:], 0
    j = min(len(bus), i + len(snd))
    if j > i:
        bus[i:j] += snd[: j - i]


# ---------------------------------------------------------------- audio
def voice_envelope(voice, win=0.12):
    mono = np.abs(voice).mean(axis=1)
    k = int(win * SR)
    env = np.convolve(mono, np.ones(k) / k, mode="same")
    return env


def build_audio(voice, cues):
    n = len(voice)
    sfx = np.zeros((n + SR * 3, 2))
    for c in cues.get("impact", []):
        add(sfx, make_impact(c.get("size", 1.0)) * db(-9), c["t"] - 0.005)
    # rotate whoosh character + direction so consecutive cuts never sound the same;
    # a cue can force {"t":..,"kind":..,"dir":..}
    for k, c in enumerate(cues.get("whoosh", [])):
        c = c if isinstance(c, dict) else {"t": c}
        kind = c.get("kind", WHOOSH_ROTATION[k % len(WHOOSH_ROTATION)])
        direction = c.get("dir", 1 if k % 2 == 0 else -1)
        w, peak = make_whoosh_kind(kind, direction)
        add(sfx, w * db(-9 + c.get("db", 0)), c["t"] - peak)
    for r in cues.get("riser", []):
        add(sfx, make_riser(r["to"] - r["from"], r.get("size", 1.0)) * db(-12), r["from"])
    sfx = sfx[:n] * db(cues.get("sfx_db", 0))
    # duck SFX tails ~5 dB while someone is talking so words stay on top
    venv = voice_envelope(voice)
    vduck = onepole_lp(np.clip(venv / (np.percentile(venv, 60) + 1e-9), 0, 1), 8)
    sfx *= (1 - 0.45 * vduck)[:, None]

    if "drone" in cues:
        d = cues["drone"]
        until = d.get("until", n / SR)
        bed = np.zeros((n, 2))
        add(bed, make_drone(until), 0)
        # duck the bed under the voices (~7 dB)
        env = voice_envelope(voice)
        thr = np.percentile(env, 60)
        duck = np.clip(env / (thr + 1e-9), 0, 1)
        duck = onepole_lp(duck, 4)  # smooth
        bed *= (db(d.get("level_db", -30)) * (1 - 0.55 * duck))[:, None]
        sfx += bed

    mix = voice + sfx
    peak = np.abs(mix).max()
    if peak > db(-1):  # soft limit
        c = db(-1)
        mix = np.where(np.abs(mix) < 0.8 * c, mix,
                       np.sign(mix) * (0.8 * c + 0.2 * c * np.tanh((np.abs(mix) - 0.8 * c) / (0.2 * c))))
    return mix.astype(np.float32)


# ---------------------------------------------------------------- video
def ease_out(u):
    return 1 - (1 - np.clip(u, 0, 1)) ** 3


def camera(t, cues):
    """Returns (scale, dx, dy) at time t."""
    s, dx, dy = 1.0, 0.0, 0.0
    for a, b in cues.get("push", []):
        if a <= t < b:
            s += 0.03 * (t - a) / max(0.1, b - a)
    for z in cues.get("zoom", []):
        dt = t - z["t"]
        if dt < 0:
            continue
        if z["kind"] == "pullback":
            s += z["amt"] * (1 - ease_out(dt / 0.6))
        elif z["kind"] == "punch":
            if "until" in z and t >= z["until"]:
                continue
            s += z["amt"] * ease_out(dt / 0.12) - z["amt"] * 0.5 * ease_out((dt - 0.12) / 0.5) * (dt > 0.12)
            if z.get("shake") and dt < 0.35:
                k = np.exp(-dt * 12)
                dx += 7 * k * np.sin(dt * 95)
                dy += 5 * k * np.cos(dt * 120)
    return s, dx, dy


def main():
    src, cues_path, out = sys.argv[1:4]
    cues = json.load(open(cues_path))
    raw = subprocess.check_output(["ffmpeg", "-v", "error", "-i", src, "-vn", "-ac", "2", "-ar", str(SR),
                                   "-f", "f32le", "-"])
    voice = np.frombuffer(raw, np.float32).reshape(-1, 2).astype(np.float64)
    mix = build_audio(voice, cues)
    wav = out + ".mix.f32"
    mix.tofile(wav)

    fps_s = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                     "stream=r_frame_rate", "-of", "csv=p=0", src]).decode().strip()
    n_, d_ = map(int, fps_s.split("/"))
    fps = n_ / d_
    rd = subprocess.Popen(["ffmpeg", "-v", "error", "-i", src, "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
                          stdout=subprocess.PIPE)
    wr = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
                           "-r", fps_s, "-i", "-", "-f", "f32le", "-ar", str(SR), "-ac", "2", "-i", wav,
                           "-map", "0:v", "-map", "1:a", "-c:v", "libx264", "-crf", "17", "-preset", "medium",
                           "-pix_fmt", "yuv420p", "-color_primaries", "bt709", "-color_trc", "bt709",
                           "-colorspace", "bt709", "-c:a", "aac", "-b:a", "256k", "-shortest",
                           "-movflags", "+faststart", out], stdin=subprocess.PIPE)
    fsize, fi = W * H * 3, 0
    while True:
        buf = rd.stdout.read(fsize)
        if len(buf) < fsize:
            break
        s, dx, dy = camera(fi / fps, cues)
        if abs(s - 1) > 1e-4 or dx or dy:
            f = np.frombuffer(buf, np.uint8).reshape(H, W, 3)
            M = np.float32([[s, 0, (1 - s) * W / 2 + dx], [0, s, (1 - s) * H / 2 + dy]])
            buf = cv2.warpAffine(f, M, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT).tobytes()
        wr.stdin.write(buf)
        fi += 1
    wr.stdin.close()
    wr.wait()
    rd.wait()
    subprocess.run(["rm", "-f", wav])
    print(f"sfx pass: {fi} frames -> {out}")


if __name__ == "__main__":
    main()
