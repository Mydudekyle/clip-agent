#!/usr/bin/env python3
"""
Burn animated word-timed captions onto a vertical clip in one of several styles.
This ffmpeg build has no drawtext/subtitles filter, so frames are composited
with PIL and piped back into ffmpeg.

usage: /usr/bin/python3 caption_styles.py CLIP.mp4 WHISPER.json OUT.mp4 STYLE [fixes.json]
  WHISPER.json = whisper-cli -ml 1 -sow -oj output (one word per segment)
  fixes.json   = optional {"wrong word": "right word"} replacements (exact token match)
"""
import json
import os
import subprocess
import sys

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

SYS = "/System/Library/Fonts/"
SUP = SYS + "Supplemental/"
FONTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts") + "/"  # see fetch_fonts.sh
W, H = 1080, 1920
Y_CENTER = 818  # split-screen seam (matches SPLIT_TOP in build_vertical_split.py)
Y_CLOSEUP = 1250  # close-up shots: between chest and stomach, below the face
NAVY = (18, 34, 78)  # jersey navy, a touch darker for outlines

STYLES = {
    # A: uppercase chunk, white w/ heavy outline, active word turns yellow
    "A_highlight": dict(font=(SUP + "Arial Black.ttf", 0), size=92, upper=True, max_words=3, max_chars=20,
                        fill=(255, 255, 255), active=(255, 214, 0), stroke=9, stroke_fill=(0, 0, 0),
                        shadow=True, mode="highlight"),
    # B: one big word at a time with a quick scale pop
    "B_single_word": dict(font=(SUP + "Impact.ttf", 0), size=150, upper=True, max_words=1, max_chars=99,
                          fill=(255, 255, 255), active=(255, 255, 255), stroke=10, stroke_fill=(0, 0, 0),
                          shadow=True, mode="pop"),
    # C: clean sentence-case 2-liner , soft shadow
    "C_clean": dict(font=(SYS + "Avenir Next.ttc", 2), size=74, upper=False, max_words=8, max_chars=24,
                    fill=(255, 255, 255), active=(255, 255, 255), stroke=0, stroke_fill=(0, 0, 0),
                    shadow=True, mode="static", lines=2),
    # D: active word gets a colored box behind it (karaoke box)
    "D_word_box": dict(font=(SYS + "Avenir Next.ttc", 8), size=90, upper=True, max_words=3, max_chars=20,
                       fill=(255, 255, 255), active=(255, 255, 255), box=(108, 59, 201), stroke=7,
                       stroke_fill=(0, 0, 0), shadow=False, mode="box"),
    # E: white text on a black pill, active word in gold, words appear as they're said
    "E_pill_build": dict(font=(SUP + "DIN Condensed Bold.ttf", 0), size=108, upper=True, max_words=4,
                         max_chars=20, fill=(255, 255, 255), active=(240, 190, 60), stroke=0,
                         stroke_fill=(0, 0, 0), shadow=False, mode="pill"),
    # F: A's line of words in the jersey blue/white, active word springs in like B
    "F_blue_spring": dict(font=(SUP + "Arial Black.ttf", 0), size=92, upper=True, max_words=3, max_chars=20,
                          fill=(255, 255, 255), active=(70, 150, 255), stroke=10, stroke_fill=NAVY,
                          shadow=True, shadow_fill=(8, 16, 40), mode="spring"),
    # G: same as F but in Montserrat Black (pro caption font)
    "G_montserrat": dict(font=(FONTS + "Montserrat-VF.ttf", 0, 900), size=88, upper=True, max_words=3,
                         max_chars=20, fill=(255, 255, 255), active=(70, 150, 255), stroke=9, stroke_fill=NAVY,
                         shadow=True, shadow_fill=(8, 16, 40), mode="spring"),
    # H: same as F but in Anton (tall condensed sports font)
    "H_anton": dict(font=(FONTS + "Anton-Regular.ttf", 0), size=118, upper=True, max_words=3, max_chars=22,
                    fill=(255, 255, 255), active=(70, 150, 255), stroke=9, stroke_fill=NAVY,
                    shadow=True, shadow_fill=(8, 16, 40), mode="spring"),
    # I: varsity -- jersey lettering: fill, white inner outline, navy outer outline, solid 3D drop
    "I_varsity": dict(font=(FONTS + "ArchivoBlack-Regular.ttf", 0), size=90, upper=True, max_words=3,
                      max_chars=20, mode="fx", fill=(255, 255, 255), active=(70, 150, 255),
                      s1=4, c1=(70, 150, 255), s2=7, c2=NAVY, extrude=10, ext_c=(6, 12, 32),
                      active_s1c=(255, 255, 255)),
    # J: glow -- Montserrat Black italic, soft shadow, active word blue with a blue glow
    "J_glow": dict(font=(FONTS + "Montserrat-VF.ttf", 0, 900), size=92, upper=True, max_words=3,
                   max_chars=20, mode="fx", fill=(255, 255, 255), active=(110, 175, 255),
                   s1=0, s2=0, soft_shadow=True, glow=(40, 120, 255), skew=0.12),
    # K: broadcast -- gradient fill (white->silver, sky->royal for active), navy outline, 3D drop
    "K_broadcast": dict(font=(SUP + "Arial Black.ttf", 0), size=88, upper=True, max_words=3, max_chars=20,
                        mode="fx", grad=((255, 255, 255), (196, 204, 220)),
                        grad_active=((150, 205, 255), (30, 95, 230)), s1=0, s2=7, c2=NAVY,
                        extrude=8, ext_c=(10, 20, 50), skew=0.08),
    # L: K's gradient, but focus on the spoken word: it's full size, springs harder, gets a
    # silver-white inner stroke and a brushed/sheen texture; other words are smaller and dimmer
    "L_broadcast_focus": dict(font=(SUP + "Arial Black.ttf", 0), size=96, upper=True, max_words=3,
                              max_chars=20, mode="fx", focus=True, rest_scale=0.82,
                              grad=((222, 226, 234), (160, 168, 184)), rest_alpha=0.82,
                              grad_active=((160, 212, 255), (28, 92, 228)), texture=True,
                              s1=0, s2=5, c2=NAVY, extrude=5, ext_c=(10, 20, 50),
                              act=dict(s1=7, c1=(255, 255, 255), s2=6, c2=NAVY, extrude=9,
                                       inner=3, inner_c=NAVY),
                              skew=0.08),
}


def focus_spring(age):
    """Spoken word: 0.82 -> overshoot ~1.17 -> settle 1.0."""
    if age >= 0.45:
        return 1.0
    a = max(age, 0.0)
    return 1 - 0.18 * np.exp(-10 * a) * np.cos(28 * a) + 0.12 * np.exp(-((a - 0.09) / 0.05) ** 2)


_TEX = {}


def texture(h, w):
    """Brushed-metal streaks + fine grain, ~1.0 mean, cached per size."""
    if (h, w) not in _TEX:
        rng = np.random.default_rng(7)
        n = rng.normal(0, 1, (h, w)).astype(np.float32)
        streak = cv2_blur(cv2_blur(n, (151, 1)), (1, 3))  # long soft horizontal brushing
        grain = rng.normal(0, 1, (h, w)).astype(np.float32)
        _TEX[(h, w)] = 1 + 0.045 * streak / (streak.std() + 1e-6) + 0.03 * grain
    return _TEX[(h, w)]


def cv2_blur(a, k):
    import cv2
    return cv2.blur(a, k)


def tint(mask, color, alpha=1.0):
    img = Image.new("RGBA", mask.size, color + (0,))
    img.putalpha(mask.point(lambda v: int(v * alpha)))
    return img


def word_sprite(text, font, st, is_active):
    """Render one word with layered effects; returns RGBA sprite and its pad."""
    if is_active and "act" in st:
        st = {**st, **st["act"]}
    s1, s2 = st.get("s1", 0), st.get("s2", 0)
    ext = st.get("extrude", 0)
    pad = s1 + s2 + ext + 40
    l, t, r, b = font.getbbox(text)
    asc, desc = font.getmetrics()
    Wd, Hd = int(r) + 2 * pad, asc + desc + 2 * pad

    def mask(stroke):
        m = Image.new("L", (Wd, Hd), 0)
        ImageDraw.Draw(m).text((pad, pad), text, font=font, fill=255, stroke_width=stroke, stroke_fill=255)
        return m

    m0 = mask(0)
    m1 = mask(s1) if s1 else m0
    m2 = mask(s1 + s2) if s2 else m1
    out = Image.new("RGBA", (Wd, Hd), (0, 0, 0, 0))

    if st.get("soft_shadow"):
        sh = ImageChops.offset(m2, 4, 10).filter(ImageFilter.GaussianBlur(12))
        out = Image.alpha_composite(out, tint(sh, (0, 0, 0), 0.85))
    if is_active and st.get("glow"):
        g = m2.filter(ImageFilter.MaxFilter(9)).filter(ImageFilter.GaussianBlur(18))
        out = Image.alpha_composite(out, tint(g, st["glow"], 1.0))
        out = Image.alpha_composite(out, tint(g, st["glow"], 0.6))
    if ext:
        e = Image.new("L", (Wd, Hd), 0)
        for k in range(1, ext + 1):
            e = ImageChops.lighter(e, ImageChops.offset(m2, k // 2, k))
        out = Image.alpha_composite(out, tint(e, st["ext_c"]))
    if s2:
        out = Image.alpha_composite(out, tint(m2, st["c2"]))
    if s1:
        c1 = st.get("active_s1c", st["c1"]) if is_active else st["c1"]
        out = Image.alpha_composite(out, tint(m1, c1))
    if st.get("inner"):  # thin dark line between fill and the white stroke so the stroke reads
        out = Image.alpha_composite(out, tint(mask(st["inner"]), st.get("inner_c", (0, 0, 0))))

    if "grad" in st:
        top, bot = st["grad_active"] if is_active else st["grad"]
        y0, y1 = pad + t, pad + b
        ramp = np.clip((np.arange(Hd) - y0) / max(1, y1 - y0), 0, 1)[:, None]
        col = (np.array(top) * (1 - ramp) + np.array(bot) * ramp).astype(np.uint8)
        g = np.repeat(col[:, None, :], Wd, axis=1)
        if is_active and st.get("texture"):
            gf = g.astype(np.float32) * texture(Hd, Wd)[..., None]
            # specular sheen: soft bright band across the upper third of the letters
            yy = (np.arange(Hd) - (y0 + 0.30 * (y1 - y0))) / max(1, 0.18 * (y1 - y0))
            gf += 40 * np.exp(-yy ** 2)[:, None, None]
            g = np.clip(gf, 0, 255).astype(np.uint8)
        fill = Image.fromarray(np.dstack([g, np.asarray(m0)[..., None]]).astype(np.uint8))
        out = Image.alpha_composite(out, fill)
    else:
        out = Image.alpha_composite(out, tint(m0, st["active"] if is_active else st["fill"]))
    if not is_active and st.get("rest_alpha"):
        a = np.asarray(out).copy()
        a[..., 3] = (a[..., 3] * st["rest_alpha"]).astype(np.uint8)
        out = Image.fromarray(a)
    return out, pad


def render_fx(card, t, st, font, cache, yc):
    words = [w["t"].upper() if st["upper"] else w["t"] for w in card["words"]]
    active = -1
    for i, w in enumerate(card["words"]):
        if t >= w["s"] - 0.02:
            active = i
    focus = st.get("focus")
    sp = focus_spring if focus else spring
    wscale = round(float(sp(t - card["words"][active]["s"])), 2) if active >= 0 else 1.0
    key = ("fx", id(card), active, wscale, yc)
    if key in cache:
        return cache[key]
    sk = ("sprites", id(card), active)
    if sk not in cache:
        if focus:  # resting words drawn natively at the smaller size for crisp edges
            rest_font = load_font(st, int(st["size"] * st["rest_scale"]))
            cache[sk] = [word_sprite(w, font if i == active else rest_font, st, i == active)
                         for i, w in enumerate(words)]
        else:
            cache[sk] = [word_sprite(w, font, st, i == active) for i, w in enumerate(words)]
    sprites = cache[sk]

    d = ImageDraw.Draw(Image.new("L", (1, 1)))
    space = d.textlength(" ", font=font) * 0.9
    if focus:  # measure at rest size (+ headroom for the one full-size word)
        if "wrapfont" not in cache:
            cache["wrapfont"] = load_font(st, int(st["size"] * (st["rest_scale"] + 0.08)))
        rows = wrap(words, cache["wrapfont"], d, W - 110, 2)
    else:
        rows = wrap(words, font, d, W - 110, 2)
    asc, desc = font.getmetrics()
    lh = int((asc + desc) * 1.05)
    y0 = yc - lh * len(rows) // 2
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    rs = st.get("rest_scale", 1.0) if focus else 1.0
    later = []  # spoken word drawn last so its overshoot sits on top
    for r, row in enumerate(rows):
        # slots: resting words at rest size; spoken word's slot is its settled size
        # (overshoot spills into the gaps, so neighbours don't jitter)
        base = [d.textlength(words[i], font=font) for i in row]
        widths = [b * (1.0 if (focus and i == active) else rs) * (wscale if (not focus and i == active) else 1)
                  for i, b in zip(row, base)]
        gap = space * (1.25 if focus else 1)
        total = sum(widths) + gap * (len(row) - 1)
        x = (W - total) / 2
        for i, wd in zip(row, widths):
            spr, pad = sprites[i]
            sc = wscale if i == active else 1.0
            native = 1.0 if (not focus or i == active) else rs  # sprite already at this size
            if sc != 1.0:
                spr = spr.resize((max(1, int(spr.width * sc)), max(1, int(spr.height * sc))), Image.BICUBIC)
            hh = (asc + desc) * native * sc
            cx = x + wd / 2
            tw = (spr.width - 2 * pad * sc)
            ox = cx - tw / 2 - pad * sc
            oy = y0 + r * lh + ((asc + desc) - hh) / 2 - pad * sc
            (later if i == active else []).append((spr, ox, oy))
            if i != active:
                img.alpha_composite(spr, (int(ox), int(oy)))
            x += wd + gap
    for spr, ox, oy in later:
        img.alpha_composite(spr, (int(ox), int(oy)))
    if st.get("skew"):
        k = st["skew"]
        img = img.transform(img.size, Image.AFFINE, (1, k, -k * yc, 0, 1, 0), Image.BICUBIC)
    a = np.asarray(img).astype(np.float32)
    res = (a[..., :3], a[..., 3:4] / 255.0)
    cache[key] = res
    return res


def load_font(st, size):
    spec = st["font"]
    f = ImageFont.truetype(spec[0], size, index=spec[1])
    if len(spec) > 2:  # variable font weight
        f.set_variation_by_axes([spec[2]])
    return f


def spring(age):
    """Damped spring: starts at 0.65, overshoots to ~1.1, settles at 1.0 by ~0.3s."""
    if age >= 0.4:
        return 1.0
    a = max(age, 0.0)
    return 1 - 0.35 * np.exp(-12 * a) * np.cos(30 * a)


LEAD = 0.10  # show each word slightly before it's heard; captions exactly on the sound read as late


def load_words(path, fixes):
    d = json.load(open(path))
    words = []
    for s in d["transcription"]:
        t = s["text"].strip()
        if not t:
            continue
        t = fixes.get(t, t)
        words.append({"s": max(0.0, s["offsets"]["from"] / 1000 - LEAD),
                      "e": max(0.0, s["offsets"]["to"] / 1000 - LEAD), "t": t})
    return words


def chunk(words, max_words, max_chars):
    cards, cur = [], []
    for i, w in enumerate(words):
        if cur:
            text_len = len(" ".join(x["t"] for x in cur + [w]))
            gap = w["s"] - cur[-1]["e"]
            if len(cur) >= max_words or text_len > max_chars or gap > 0.45 or cur[-1]["t"][-1] in ".?!,":
                cards.append(cur)
                cur = []
        cur.append(w)
    if cur:
        cards.append(cur)
    out = []
    for i, c in enumerate(cards):
        end = c[-1]["e"]
        if i + 1 < len(cards) and cards[i + 1][0]["s"] - end < 0.35:
            end = cards[i + 1][0]["s"]  # no flicker between close cards
        out.append({"s": c[0]["s"], "e": end + 0.05, "words": c})
    return out


def wrap(words, font, draw, max_w, lines):
    """Greedy-wrap word dicts into rows (lists of indices)."""
    rows, cur = [], []
    for i, w in enumerate(words):
        test = " ".join(words[j] for j in cur + [i])
        if cur and draw.textlength(test, font=font) > max_w and len(rows) < lines - 1:
            rows.append(cur)
            cur = []
        cur.append(i)
    rows.append(cur)
    return rows


def render(card, t, st, font, cache, yc=Y_CENTER):
    words = [w["t"].upper() if st["upper"] else w["t"] for w in card["words"]]
    active = -1
    for i, w in enumerate(card["words"]):
        if t >= w["s"] - 0.02:
            active = i
    mode = st["mode"]
    scale = 1.0
    if mode == "pop":
        age = t - card["s"]
        scale = 0.7 + 0.3 * min(1, age / 0.09) + 0.06 * max(0, 1 - abs(age - 0.09) / 0.06)
        scale = round(scale, 2)
    wscale = 1.0
    if mode == "spring" and active >= 0:
        wscale = round(float(spring(t - card["words"][active]["s"])), 2)
    shown = len(words) if mode != "pill" else active + 1
    key = (id(card), active, scale, shown, wscale, yc)
    if key in cache:
        return cache[key]

    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    f = font if scale == 1.0 else load_font(st, int(st["size"] * scale))
    rows = wrap(words, f, d, W - 90, st.get("lines", 2))
    asc, desc = f.getmetrics()
    lh = int((asc + desc) * 1.08)
    y0 = yc - lh * len(rows) // 2
    space = d.textlength(" ", font=f)

    layout = []  # (idx, x, y, w)
    for r, row in enumerate(rows):
        widths = [d.textlength(words[i], font=f) for i in row]
        if mode == "spring":  # leave room for the active word's overshoot
            space_r = [max(0.0, wscale - 1) * wd if i == active else 0 for i, wd in zip(row, widths)]
            widths = [wd + sr for wd, sr in zip(widths, space_r)]
        total = sum(widths) + space * (len(row) - 1)
        x = (W - total) / 2
        for i, wd in zip(row, widths):
            layout.append((i, x, y0 + r * lh, wd))
            x += wd + space

    def word_font(i, x, y, wd):
        """Active word in spring mode is drawn scaled about its own center."""
        if mode != "spring" or i != active or wscale == 1.0:
            return f, x, y
        sf = load_font(st, max(8, int(st["size"] * wscale)))
        nw = d.textlength(words[i], font=sf)
        a2, d2 = sf.getmetrics()
        return sf, x + (wd - nw) / 2, y + ((asc + desc) - (a2 + d2)) / 2

    if mode == "pill" and shown > 0:
        vis = [l for l in layout if l[0] < shown]
        for r in sorted(set(l[2] for l in vis)):
            rl = [l for l in vis if l[2] == r]
            x1, x2 = rl[0][1] - 34, rl[-1][1] + rl[-1][3] + 34
            d.rounded_rectangle([x1, r - 6, x2, r + lh - 4], radius=lh // 2, fill=(0, 0, 0, 215))

    if mode == "box" and active >= 0:
        i, x, y, wd = layout[active]
        d.rounded_rectangle([x - 18, y - 2, x + wd + 18, y + lh - 6], radius=16, fill=st["box"] + (255,))

    if st["shadow"]:
        sh = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        sd = ImageDraw.Draw(sh)
        sc = st.get("shadow_fill", (0, 0, 0)) + (200,)
        for i, x, y, wd in layout:
            if i < shown:
                ff, xx, yy = word_font(i, x, y, wd)
                sd.text((xx + 4, yy + 8), words[i], font=ff, fill=sc, stroke_width=st["stroke"], stroke_fill=sc)
        sh = sh.filter(ImageFilter.GaussianBlur(10))
        img = Image.alpha_composite(img, sh)
        d = ImageDraw.Draw(img)

    for i, x, y, wd in layout:
        if i >= shown:
            continue
        color = st["active"] if (i == active and mode in ("highlight", "pill", "spring")) else st["fill"]
        ff, x, y = word_font(i, x, y, wd)
        d.text((x, y), words[i], font=ff, fill=color + (255,),
               stroke_width=st["stroke"] if mode != "box" or i != active else 0,
               stroke_fill=st["stroke_fill"] + (255,))

    a = np.asarray(img).astype(np.float32)
    res = (a[..., :3], a[..., 3:4] / 255.0)
    cache[key] = res
    return res


def main():
    clip, wjson, out, style = sys.argv[1:5]
    fixes = json.load(open(sys.argv[5])) if len(sys.argv) > 5 else {}
    st = STYLES[style]
    font = load_font(st, st["size"])
    cards = chunk(load_words(wjson, fixes), st["max_words"], st["max_chars"])

    fps_s = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                     "stream=r_frame_rate", "-of", "csv=p=0", clip]).decode().strip()
    n, dd = map(int, fps_s.split("/"))
    fps = n / dd

    rd = subprocess.Popen(["ffmpeg", "-v", "error", "-i", clip, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                          stdout=subprocess.PIPE)
    wr = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                           "-r", fps_s, "-i", "-", "-i", clip, "-map", "0:v", "-map", "1:a", "-c:v", "libx264",
                           "-crf", "18", "-preset", "medium", "-pix_fmt", "yuv420p",
                           "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
                           "-c:a", "copy", "-movflags", "+faststart", out], stdin=subprocess.PIPE)
    cache, fi, ci = {}, 0, 0
    fsize = W * H * 3
    while True:
        buf = rd.stdout.read(fsize)
        if len(buf) < fsize:
            break
        t = fi / fps
        while ci < len(cards) and t >= cards[ci]["e"]:
            ci += 1
        frame = buf
        if ci < len(cards) and t >= cards[ci]["s"]:
            f = np.frombuffer(buf, np.uint8).reshape(H, W, 3).astype(np.float32)
            g = f[Y_CENTER - 8:Y_CENTER + 8].mean(axis=2)
            split = np.abs(g[4:8] - g[8:12]).mean() > 12  # hard seam at y=960 => split screen
            rfn = render_fx if st["mode"] == "fx" else render
            rgb, alpha = rfn(cards[ci], t, st, font, cache, Y_CENTER if split else Y_CLOSEUP)
            frame = (f * (1 - alpha) + rgb * alpha).astype(np.uint8).tobytes()
        wr.stdin.write(frame)
        fi += 1
    wr.stdin.close()
    wr.wait()
    rd.wait()
    print(f"{style}: {len(cards)} cards, {fi} frames -> {out}")


if __name__ == "__main__":
    main()
