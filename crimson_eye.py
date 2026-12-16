#!/usr/bin/env python3
# crimson_eye.py -- an ASCII eye that watches your cursor, bleeds, and finally stares back.
# usage: python3 crimson_eye.py out.mp4 [source_video_with_audio.mp4]
import os, re, subprocess, sys, wave
import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H = 720, 1280                         # portrait frame, 9:16
EYE_H = 770                              # the eye lives in the top 60 %
CW, CH = 6, 11                           # one glyph cell, in pixels
COLS, ROWS = W // CW, EYE_H // CH        # 120 x 70 cells
FPS, DUR = 30, 14.1
NF = int(round(FPS * DUR))
HANDLE = "@your.handle"                  # <- put your own watermark here
CX, CY = W / 2, 340.0                    # centre of the eyeball
A, IR = 330.0, 118.0                     # eye half-width, iris radius (px)
FD = "/usr/share/fonts/truetype/dejavu/"
MONO, MONOB = FD + "DejaVuSansMono.ttf", FD + "DejaVuSansMono-Bold.ttf"


def sm(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def bump(t, t0, w):                      # a short pulse centred on t0
    return float(np.exp(-((t - t0) / w) ** 2))


def track(keys, t):
    """smooth interpolation through (time, value, ...) waypoints"""
    ts = [k[0] for k in keys]
    if t <= ts[0]:
        return np.array(keys[0][1:], float)
    if t >= ts[-1]:
        return np.array(keys[-1][1:], float)
    i = max(j for j in range(len(ts)) if ts[j] <= t)
    u = float(sm((t - ts[i]) / (ts[i + 1] - ts[i])))
    return (1 - u) * np.array(keys[i][1:], float) + u * np.array(keys[i + 1][1:], float)


# ---------------------------------------------------------------- the script of the scene
# the cursor's path: it wanders, darts across, pokes at the pupil, then gets swallowed
CURSOR = [(0, 540, 720), (1.0, 520, 690), (1.8, 330, 300), (2.7, 140, 360), (3.7, 560, 240),
          (4.7, 300, 500), (5.6, 540, 190), (6.5, 400, 330), (7.2, 372, 345), (7.8, 372, 345),
          (8.4, 160, 440), (9.2, 90, 610), (10.1, 560, 560), (10.7, 420, 420),
          (11.5, CX, CY), (12.0, CX, CY)]
CLICKS = (7.4, 7.75)                     # two clicks: the pupil blows wide open
OPEN = [(0, .14), (0.9, .14), (1.4, 1.0), (6.9, 1.0), (7.4, 1.3), (7.9, .55), (9.0, .5),
        (9.8, .85), (10.8, .5), (11.4, .28), (11.9, 1.25), (14.1, 1.25)]
PUPIL = [(0, 30), (2, 36), (4, 30), (6.4, 48), (7.4, 92), (7.9, 60), (9.0, 30), (11.4, 26),
         (11.9, 105), (12.7, 110)]
SLIT = [(0, 0), (8.6, 0), (9.4, 1), (11.0, 1), (11.7, 0), (12.79, 0), (12.8, 1)]
BLOOD = [(0, 0), (3.8, 0), (5, .35), (8, .8), (11, 1)]
VEINS = [(0, .35), (6, .7), (8, 1.0), (14, 1.0)]
T_CLOSE = 12.8                           # hard cut to the close-up
DRIPS = [(-250, 4.2, 26), (-170, 5.0, 40), (-95, 4.6, 22), (-20, 5.4, 48),
         (55, 4.4, 31), (130, 6.0, 36), (205, 5.2, 28), (262, 6.6, 44)]   # x, start, px/s

# ---------------------------------------------------------------- glyph atlas
RAMP = " .'`,:;-~=+*ilIt1fjxcvuXYUJCQ0OZmwqpdbkhao#MW&8%B@$"
_f = ImageFont.truetype(MONO, 10)


def _glyph(ch):
    im = Image.new("L", (CW, CH), 0)
    ImageDraw.Draw(im).text((0, -1), ch, font=_f, fill=255)
    return np.asarray(im, np.float32) / 255


_g = [_glyph(c) for c in RAMP]
_order = np.argsort([g.mean() for g in _g])
ATLAS = np.stack([_g[i] for i in _order])
ATLAS = ATLAS[np.linspace(0, len(ATLAS) - 1, 24).astype(int)]    # 24 density levels
NL = len(ATLAS)


def ascii_render(L, C, rng, jitter=0.6):
    """L: (ROWS,COLS) density 0..1, C: (ROWS,COLS,3) colour 0..1 -> (EYE_H, W, 3) float"""
    idx = np.clip(np.rint(L * (NL - 1) + (rng.random(L.shape) - .5) * 2 * jitter), 0, NL - 1)
    idx = idx.astype(int)
    img = ATLAS[idx][..., None] * C[:, :, None, None, :]
    img = img.transpose(0, 2, 1, 3, 4).reshape(ROWS * CH, COLS * CW, 3)
    return np.clip(img * 1.55, 0, 1), int((idx > 0).sum())


# ---------------------------------------------------------------- the eye
def make_veins():
    rng = np.random.default_rng(7)
    im = Image.new("L", (W, EYE_H), 0)
    d = ImageDraw.Draw(im)
    for side in (-1, 1):
        for _ in range(17):
            x, y = CX + side * rng.uniform(250, 325), CY + rng.uniform(-35, 45)
            ang = np.arctan2(CY - y, CX - x)
            wd = rng.uniform(2.5, 5.5)
            for _s in range(int(rng.integers(14, 30))):
                ang += rng.normal(0, 0.28)
                nx_, ny_ = x + 11 * np.cos(ang), y + 11 * np.sin(ang)
                d.line([(x, y), (nx_, ny_)], fill=int(rng.uniform(150, 255)), width=int(max(1, wd)))
                x, y, wd = nx_, ny_, wd * 0.96
    arr = np.asarray(im.resize((COLS, ROWS), Image.BOX), np.float32) / 255
    return np.clip(arr * 3.0, 0, 1)


VEINMASK = make_veins()
GX, GY = np.meshgrid((np.arange(COLS) + .5) * CW - CX, (np.arange(ROWS) + .5) * CH)


def lids(nx, o):
    prof = np.clip(1 - nx ** 2, 0, 1) ** 0.72
    skew = 14 * nx
    yu = CY + skew - 150 * o * prof
    yl = CY + skew + 92 * min(o, 1.15) * prof
    return yu, yl


def eye_field(t, rms, rng):
    o = float(track(OPEN, t)[0])
    for tb in (4.9, 9.35):                                   # blinks
        o *= 1 - 0.97 * bump(t, tb, 0.07)
    for tc in CLICKS:                                        # flinch at every poke
        o *= 1 - 0.7 * bump(t, tc, 0.05)
    nx = GX / A
    yu, yl = lids(nx, o)
    inside = (GY > yu) & (GY < yl) & (np.abs(nx) < 1)
    b = float(track(BLOOD, t)[0])
    # ---- skin: sparse red digits, pale fold above the lid
    nb = np.random.default_rng(int(t * 9)).random((3, ROWS, COLS))
    spark = nb[0] < 0.03
    L = np.where(spark, 0.12 + 0.45 * nb[1], 0.02)
    C = np.where((nb[2] < 0.15)[..., None], np.array([.9, .85, .85]), np.array([.85, .08, .08]))
    fold = np.clip(yu - GY, 0, None)
    L = L + 0.35 * np.exp(-fold / 20) * (fold > 0) * (np.abs(nx) < 1.05)
    # ---- sclera
    sc = (0.88 - 0.40 * np.abs(nx) ** 3 - 0.55 * np.exp(-(GY - yu) / 26)
          - 0.25 * np.exp(-(yl - GY) / 18) + 0.07 * rng.random((ROWS, COLS)))
    vk = float(track(VEINS, t)[0])
    vein = VEINMASK * vk * (0.75 + 0.25 * np.sin(2 * np.pi * 1.1 * t))   # they throb
    scC = (1 - np.clip(vein * 1.6, 0, 1))[..., None] * np.array([1, .95, .92]) \
        + np.clip(vein * 1.6, 0, 1)[..., None] * np.array([.9, .05, .05])
    Ls, Cs = sc * (1 - 0.35 * vein), scC
    # ---- iris + pupil, following the (slightly late) cursor
    cx_, cy_ = track(CURSOR, t - 0.1)
    gx = np.clip((cx_ - CX) * 0.5, -160, 160) + 2.5 * np.sin(37 * t)
    gy = np.clip((cy_ - CY) * 0.3, -50, 50) + 1.5 * np.sin(29 * t)
    ix, iy = gx, CY + gy                                                   # GX is already centred
    dx, dy = GX - ix, GY - iy
    d = np.hypot(dx, dy) / IR
    ang = np.arctan2(dy, dx)
    fib = 0.5 + 0.5 * np.sin(ang * 46 + 3 * np.sin(ang * 7 + t * 0.4))
    Li = 0.45 + 0.50 * fib * (1 - 0.4 * d)
    Li = Li * (1 - 0.8 * np.clip((d - 0.85) / 0.15, 0, 1))                 # limbal ring
    Ci = np.stack([np.ones_like(d), 0.12 + 0.10 * fib, 0.08 + 0 * d], -1)
    s = float(track(SLIT, t)[0])
    pr = float(track(PUPIL, t)[0]) * (1 + 0.04 * np.sin(5 * t)) + 7 * rms
    rx = pr * (1 - s) + 9 * s
    ry = pr * (1 - s) + IR * 0.92 * s
    e = (dx / rx) ** 2 + (dy / ry) ** 2
    Li = np.where(e < 1, 0.0, Li + 0.45 * np.exp(-((np.sqrt(e) - 1) / 0.12) ** 2))   # rim light
    glint = ((dx + 24) / 8) ** 2 + ((dy + 24) / 6) ** 2 < 1
    Li = np.where(glint & (s < .5), 1.0, Li)
    Ci = np.where(glint[..., None] & (s < .5), np.array([1, 1, 1.]), Ci)
    if t > 11.7:                                                           # the black hole
        jag = 1 + 0.18 * np.sin(ang * 13 + t * 40) * rng.random() + 0.12 * rng.standard_normal(d.shape)
        Li = np.where(d * IR < pr * jag, 0.0, Li)
    inI = d < 1
    Li, Ci = np.where(inI, Li, Ls), np.where(inI[..., None], Ci, Cs)
    L = np.where(inside, np.clip(Li, 0, 1), L)
    C = np.where(inside[..., None], Ci, C)
    # ---- blood: pooled on the lower lid, dripping down the face
    prof = np.clip(1 - nx ** 2, 0, 1) ** 0.72
    pool = inside & (GY > yl - 26 * b * prof) & (b > 0.05)
    L = np.where(pool, np.maximum(L * 0.6, 0.55), L)
    C = np.where(pool[..., None], np.array([.9, .02, .02]), C)
    edge = (np.abs(GY - yl) < CH * 0.9) & (np.abs(nx) < 1)
    L = np.where(edge, np.maximum(L, 0.25 + 0.6 * b), L)
    C = np.where(edge[..., None] & (b > 0.05), np.array([.9, .03, .03]), C)
    for x0, t0, v in DRIPS:
        n = max(0.0, t - t0)
        ln = (n * v) ** 0.95 * (1 + 0.4 * b)
        if ln <= 0:
            continue
        ylx = lids(x0 / A, o)[1]
        m = (np.abs(GX - x0) < CW * 0.55) & (GY > ylx - 2) & (GY < ylx + ln)
        L = np.where(m, 0.9, L)
        C = np.where(m[..., None], np.array([.95, .02, .02]), C)
    return L, C


def closeup(t, rms, rng):
    z = 1 + 0.045 * (t - T_CLOSE)
    dx, dy = GX, GY - EYE_H / 2
    R = 400 * z
    d = np.hypot(dx, dy) / R
    ang = np.arctan2(dy, dx)
    fib = 0.5 + 0.5 * np.sin(ang * 70 + 4 * np.sin(ang * 9 + d * 6 - t * 0.8))
    fib2 = 0.5 + 0.5 * np.sin(ang * 23 - d * 14 + 2 * np.sin(ang * 5))
    L = 0.30 + 0.5 * fib * (0.5 + 0.5 * d) + 0.2 * fib2
    pw = 0.11 + 0.01 * np.sin(t * 9) + 0.03 * rms
    yy = dy / (R * 0.95)                                    # lens-shaped slit, pointed at both ends
    ex = (dx / R / np.maximum(pw * np.clip(1 - yy ** 2, 0, 1) ** 0.7, 1e-3)) ** 2
    ok = np.abs(yy) < 1
    L = np.where(ok & (ex < 1), 0.0, L + 0.6 * ok * np.exp(-((np.sqrt(ex) - 1) / 0.25) ** 2))
    L = L * (1 - 0.55 * sm((d - 0.78) / 0.4)) * (0.9 + 0.2 * rng.random(L.shape))
    C = np.stack([np.ones_like(d), 0.10 + 0.12 * fib, 0.08 + 0 * d], -1)
    return np.clip(L, 0, 1), C


# ---------------------------------------------------------------- post: glitch, cursor, hud
def glitch(img, g, rng):
    if g < 0.03:
        return img
    out = img.copy()
    k = int(g * 16)
    if k:
        out[..., 0] = np.roll(img[..., 0], k, axis=1)                 # chromatic split
        out[..., 2] = np.roll(img[..., 2], -k, axis=1)
        out[..., 1] = np.roll(img[..., 1], -k // 2, axis=1)
    for _ in range(int(2 + g * 9)):                                    # torn horizontal slices
        y0 = int(rng.integers(0, EYE_H - 8))
        hh = int(rng.integers(3, 12 + int(60 * g)))
        sh = int(rng.normal(0, 18 + 90 * g))
        out[y0:y0 + hh] = np.roll(out[y0:y0 + hh], sh, axis=1)
    ys = rng.integers(0, EYE_H, int(g * 40))
    out[ys] = np.clip(out[ys] + rng.random((len(ys), W, 3)) * 0.35 * np.array([0.4, 1, 1]), 0, 1)
    return out


ARROW = [(0, 0), (0, 17), (4.2, 13.2), (7.2, 20.5), (10, 19.3), (7, 12.2), (12.5, 12.2)]


def draw_cursor(draw, x, y, s=1.0):
    if s > 0.02:
        draw.polygon([(x + px * s * 1.15, y + py * s * 1.15) for px, py in ARROW],
                     fill=(255, 255, 255), outline=(0, 0, 0))


def build_code():
    """pre-render this very file, syntax coloured, as one tall image"""
    src = open(os.path.abspath(__file__), encoding="utf-8").read().splitlines()
    font, LH = ImageFont.truetype(MONO, 11), 14
    adv = font.getlength("M")
    KW = r"\b(?:def|return|for|in|if|else|elif|import|from|while|and|or|not|lambda|with|as|True|False|None|continue|try|except)\b"
    tok = re.compile(r"(#.*$)|(\"[^\"]*\"|'[^']*')|(\b\d[\d_.e]*\b)|(" + KW + r")|(\w+)|(\s+|.)")
    img = Image.new("RGB", (W, LH * len(src) + 8), (6, 24, 30))
    d = ImageDraw.Draw(img)
    for n, line in enumerate(src):
        y = n * LH + 2
        d.text((34 - font.getlength(str(n + 1)), y), str(n + 1), font=font, fill=(70, 95, 100))
        col = 0
        for m in tok.finditer(line[:104]):
            s = m.group(0)
            c = ((98, 125, 118) if m.group(1) else (42, 161, 152) if m.group(2) else
                 (211, 90, 140) if m.group(3) else (225, 120, 70) if m.group(4) else (200, 200, 185))
            if s.strip():
                d.text((46 + col * adv, y), s, font=font, fill=c)
            col += len(s)
    return np.asarray(img), LH


def load_rms(src):
    if not src or not os.path.exists(src):
        return np.zeros(NF + 5)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", src, "-ac", "1", "-ar", "16000", "/tmp/a.wav"], check=True)
    with wave.open("/tmp/a.wav") as w:
        x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
    hop = 16000 // FPS
    r = np.sqrt((x[:len(x) // hop * hop].reshape(-1, hop) ** 2).mean(1))
    r = np.clip(r / (np.percentile(r, 98) + 1e-9), 0, 1.5)
    return np.pad(np.convolve(r, [.25, .5, .25], "same"), (0, 5))


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "crimson_eye.mp4"
    src = sys.argv[2] if len(sys.argv) > 2 else None
    nframes = int(os.environ.get("LIMIT", NF))
    rms = load_rms(src)
    code, LH = build_code()
    nlines = code.shape[0] // LH
    CODE_Y, CODE_H = 846, H - 846
    vis = CODE_H // LH
    hud = ImageFont.truetype(MONO, 10)
    hudb = ImageFont.truetype(MONOB, 11)
    base = np.zeros((H, W, 3), np.uint8)
    base[EYE_H:] = (6, 24, 30)
    base[EYE_H:EYE_H + 54] = (4, 10, 12)
    base[822:846] = (8, 38, 46)
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
           "-r", str(FPS), "-i", "-"]
    if src:
        cmd += ["-i", src, "-map", "0:v", "-map", "1:a", "-c:a", "aac", "-b:a", "128k", "-shortest"]
    cmd += ["-c:v", "libx264", "-preset", "medium", "-crf", "20", "-maxrate", "6M", "-bufsize", "12M",
            "-pix_fmt", "yuv420p", out]
    pipe = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for i in range(nframes):
        t = i / FPS
        rng = np.random.default_rng(1000 + i)
        r = float(rms[i])
        if t < T_CLOSE:
            L, C = eye_field(t, r, rng)
        else:
            L, C = closeup(t, r, rng)
        eye, count = ascii_render(L, C, rng, jitter=0.6 + 0.8 * r)
        g = 0.9 * max(0, 1 - t / 1.4) + 0.5 * r ** 2 + 0.7 * (bump(t, 7.4, .08) + bump(t, 7.75, .08))
        g += 0.45 * (11.4 < t < 12.75) + 0.15 * (t >= T_CLOSE) + 0.5 * (rng.random() < 0.05)
        eye = glitch(eye, min(g, 1.0), rng)
        frame = base.copy()
        frame[:EYE_H] = (eye * 255).astype(np.uint8)
        s0 = 13 + (nlines - 13 - vis) * (t / DUR)                      # scroll through the source
        off = int(s0 * LH)
        crop = code[off:off + vis * LH].copy()
        hl = (int(s0) - int(off / LH)) + 4 + int(t * 2) % 3            # the line being "run"
        crop[hl * LH:(hl + 1) * LH] = np.clip(crop[hl * LH:(hl + 1) * LH].astype(int) + (4, 24, 28), 0, 255)
        frame[CODE_Y:CODE_Y + crop.shape[0]] = crop
        im = Image.fromarray(frame)
        dr = ImageDraw.Draw(im)
        if t < T_CLOSE:                                                # cursor (swallowed at ~11.5 s)
            cx_, cy_ = track(CURSOR, t)
            draw_cursor(dr, cx_, cy_, 1 - float(sm((t - 11.3) / 0.6)))
        dr.text((8, EYE_H + 6), HANDLE, font=hudb, fill=(235, 235, 235))
        dr.text((8, EYE_H + 24), f"frame {i:>4}    glyphs+strokes {count:>6,}    {t:5.2f}s",
                font=hud, fill=(140, 155, 160))
        dr.text((8, 828), "crimson_eye.py", font=hud, fill=(225, 225, 215))
        dr.text((W - 8 - hud.getlength("running  .  30 fps") - 12, 828), "\u25cf", font=hud, fill=(80, 200, 110))
        dr.text((W - 8 - hud.getlength("running  .  30 fps"), 828), "running  .  30 fps", font=hud, fill=(80, 200, 110))
        pipe.stdin.write(np.asarray(im).tobytes())
    pipe.stdin.close()
    pipe.wait()


if __name__ == "__main__":
    main()
