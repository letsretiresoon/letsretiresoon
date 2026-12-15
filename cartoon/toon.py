"""Cartoon v2: no gags. Facial expressions, dramatic zooms, real handheld shake,
a car you can read, rain outside, neck tucked in the hoodie."""
import cairo, json, math, random, subprocess, sys, numpy as np

S, OUT, SRC = sys.argv[1], sys.argv[2], sys.argv[3]
PREVIEW = len(sys.argv) > 4
W, H, FPS = 1080, 1920, 30

# ---------------- cuts (source seconds) ----------------
KEEP = [(0.85, 3.30), (5.20, 6.95), (9.05, 10.70), (12.05, 14.15), (16.50, 19.90),
        (22.00, 25.20), (27.00, 30.30), (38.20, 45.60), (47.30, 50.20)]
starts, acc = [], 0.0
for a, b in KEEP:
    starts.append(acc); acc += b - a
TOTAL = acc + 0.5
NF = int(round(TOTAL * FPS))
def src_time(t):
    for (a, b), s in zip(KEEP, starts):
        if t < s + (b - a): return a + max(0.0, t - s)
    return KEEP[-1][1] + (t - TOTAL + 0.5)
src_frames = [src_time(i / FPS) for i in range(NF)]

# ---------------- lip sync ----------------
aud = np.fromfile(f"{S}/audio.f32", dtype=np.float32); SR = 16000
def band_energy(ts):
    i = int(ts * SR); seg = aud[max(0, i - 400): i + 400]
    if len(seg) < 800: return 0.0
    f = np.abs(np.fft.rfft(seg * np.hanning(len(seg)))); fr = np.fft.rfftfreq(len(seg), 1 / SR)
    return float(np.sum(f[(fr > 300) & (fr < 3000)]))
words = json.load(open(f"{S}/words.json"))
def in_word(ts): return any(w["s"] - 0.03 <= ts <= w["e"] + 0.03 for w in words)
en = np.array([band_energy(t) for t in src_frames])
lo, hi = np.percentile(en, 30), np.percentile(en, 97)
mouth = np.clip((en - lo) / (hi - lo + 1e-9), 0, 1)
mouth = np.array([m if in_word(t) else 0.0 for m, t in zip(mouth, src_frames)])
sm = np.zeros_like(mouth)
for i in range(NF):
    p = sm[i - 1] if i else 0
    sm[i] = p + (mouth[i] - p) * (0.75 if mouth[i] > p else 0.4)
mouth = sm

# ---------------- expressions ----------------
# keys: brow_in (worried inner raise), furrow (angry), brow_up (both up), lid (0 open..1 shut),
# wide (eyes bigger), look_up, look_down, curve (-1 frown..1 smile), tremble, gloss, tilt_up, yaw
BASE = dict(brow_in=0, furrow=0, brow_up=0, lid=0.1, wide=0, look_up=0, look_down=0,
            curve=0, tremble=0, gloss=0, tilt_up=0, yaw=0)
EXPR = {
    "plead":   dict(brow_in=1, lid=0.05, look_up=1, curve=-0.35, tilt_up=1, gloss=0.4),
    "sad":     dict(brow_in=0.8, lid=0.4, look_down=0.6, curve=-0.8, yaw=-0.3),
    "stress":  dict(brow_in=0.7, furrow=0.3, wide=0.6, curve=-0.5),
    "panic":   dict(brow_in=0.9, wide=1, curve=-0.6, brow_up=0.3),
    "annoyed": dict(furrow=0.7, lid=0.55, curve=-0.55, yaw=0.35),
    "crushed": dict(brow_in=1, lid=0.35, look_down=0.4, curve=-1, tremble=1, gloss=1, tilt_up=-0.3),
    "intense": dict(brow_in=0.6, furrow=0.4, lid=0.25, look_up=0.6, curve=-0.2, tilt_up=0.6),
    "begging": dict(brow_in=1, wide=0.5, look_up=0.8, curve=-0.3, tilt_up=0.8, gloss=0.5),
    "greedy":  dict(wide=1, brow_up=1, curve=0.85),
    "matter":  dict(lid=0.4, curve=0.1, yaw=-0.2),
    "bliss":   dict(lid=1, curve=0.8, brow_up=0.4, tilt_up=0.4),
}
TL = [(0.0, "plead"), (5.2, "sad"), (9.05, "stress"), (12.05, "panic"), (16.5, "annoyed"),
      (22.0, "crushed"), (27.0, "plead"), (38.2, "intense"), (40.9, "begging"),
      (43.9, "greedy"), (47.3, "matter"), (48.0, "bliss")]
def expr_at(ts):
    cur = dict(BASE, **EXPR[TL[0][1]])
    for (t0, name) in TL[1:]:
        if ts < t0: break
        k = min(1, (ts - t0) / 0.22); k = k * k * (3 - 2 * k)
        tgt = dict(BASE, **EXPR[name])
        cur = {key: cur[key] + (tgt[key] - cur[key]) * k for key in cur}
    return cur

# ---------------- camera: dramatic zooms ----------------
# (source time, zoom, seconds to get there). Short = snap zoom, long = slow push.
ZK = [(0.0, 1.0, .01), (0.85, 1.22, .12), (1.7, 1.30, 1.4),
      (5.2, 1.05, .12), (5.35, 1.14, 1.5),
      (9.18, 1.24, .10), (12.18, 1.42, .10),
      (16.5, 1.0, .12),
      (22.0, 1.0, .01), (22.05, 1.62, 3.2),
      (27.0, 1.06, .12), (27.5, 1.22, 2.6),
      (38.2, 1.10, .12), (38.9, 1.28, 2.4),
      (41.56, 1.45, .10),
      (43.94, 1.85, .08),
      (47.06, 1.0, .10),
      (48.6, 1.16, 1.6)]
def zoom_at(ts):
    v = ZK[0][1]; kick = 0.0
    for t0, z, d in ZK:
        if ts < t0: break
        k = min(1, (ts - t0) / d)
        e = 1 - (1 - k) ** 3 if d < .2 else k * k * (3 - 2 * k)
        v = v + (z - v) * e
        if d < .2 and ts - t0 < .35: kick = max(kick, 1 - (ts - t0) / .35)
    return v, kick

# ---------------- camera: handheld shake ----------------
sh = json.load(open(f"{S}/shake.json"))
sx, sy = np.array(sh["x"]), np.array(sh["y"])
def hp(v, n):
    return v - np.convolve(np.pad(v, n, mode="edge"), np.ones(n) / n, "same")[n:-n]
jx, jy = hp(sx, 30) * W, hp(sy, 30) * H
def shake(i, ts, kick, intensity):
    k = min(len(jx) - 1, int(ts * FPS)); t = i / FPS
    # the real phone movement, made bigger so it reads, plus handheld drift
    x = np.clip(jx[k] * 5, -40, 40) + 13 * math.sin(t * 1.1) + 7 * math.sin(t * 2.7 + 1) + 3 * math.sin(t * 7.9)
    y = np.clip(jy[k] * 5, -40, 40) + 11 * math.sin(t * 0.8 + 2) + 6 * math.sin(t * 3.3) + 3 * math.sin(t * 9.1 + .5)
    r = 0.012 * math.sin(t * 0.9 + .4) + 0.005 * math.sin(t * 3.1)
    x *= intensity; y *= intensity; r *= intensity
    if kick > 0:  # jolt on every snap zoom
        x += 26 * kick * math.sin(t * 55); y += 18 * kick * math.cos(t * 47); r += .015 * kick * math.sin(t * 40)
    return x, y, r

# ---------------- drawing helpers ----------------
def hexc(h, a=1.0):
    h = h.lstrip("#"); return tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)) + (a,)
def fill(cr, c, a=1.0): cr.set_source_rgba(*hexc(c, a)); cr.fill()
def ink(cr, w=7, c="#141414"): cr.set_source_rgba(*hexc(c)); cr.set_line_width(w); cr.stroke()
def fill_ink(cr, c, w=7, a=1.0): cr.set_source_rgba(*hexc(c, a)); cr.fill_preserve(); ink(cr, w)
def rrect(cr, x, y, w, h, r):
    cr.new_sub_path()
    cr.arc(x + w - r, y + r, r, -math.pi / 2, 0); cr.arc(x + w - r, y + h - r, r, 0, math.pi / 2)
    cr.arc(x + r, y + h - r, r, math.pi / 2, math.pi); cr.arc(x + r, y + r, r, math.pi, 1.5 * math.pi)
    cr.close_path()
def ellipse(cr, x, y, rx, ry):
    cr.save(); cr.translate(x, y); cr.scale(rx, ry); cr.arc(0, 0, 1, 0, 2 * math.pi); cr.restore()
def poly(cr, pts):
    cr.move_to(*pts[0]); [cr.line_to(*p) for p in pts[1:]]; cr.close_path()

random.seed(7)
STREAKS = [(random.random(), random.random(), random.uniform(.7, 1.4)) for _ in range(120)]
BEADS = [(random.random(), random.random(), random.uniform(4, 12), random.uniform(.03, .2)) for _ in range(60)]
TREES = [(random.uniform(-.1, 1.1), random.uniform(.55, .8), random.uniform(60, 140)) for _ in range(9)]

def rainy_glass(cr, pts, t, x0, x1, y0, y1, dim=1.0):
    cr.save(); poly(cr, pts); cr.clip()
    g = cairo.LinearGradient(0, y0, 0, y1)  # dark storm sky
    g.add_color_stop_rgb(0, .42 * dim, .47 * dim, .53 * dim)
    g.add_color_stop_rgb(.55, .62 * dim, .66 * dim, .70 * dim)
    g.add_color_stop_rgb(1, .30 * dim, .33 * dim, .36 * dim)
    cr.rectangle(x0 - 50, y0 - 50, x1 - x0 + 100, y1 - y0 + 100); cr.set_source(g); cr.fill()
    for u, v, r in TREES:  # blurry trees / poles outside
        ellipse(cr, x0 + u * (x1 - x0), y0 + v * (y1 - y0), r, r * 1.6)
        cr.set_source_rgba(.22 * dim, .27 * dim, .26 * dim, .55); cr.fill()
    cr.rectangle(x0 + .7 * (x1 - x0), y0 + .25 * (y1 - y0), 14, (y1 - y0)); cr.set_source_rgba(.18, .2, .22, .5); cr.fill()
    # rain falling outside
    cr.set_line_cap(cairo.LINE_CAP_ROUND)
    for u, v, sp in STREAKS:
        x = x0 + u * (x1 - x0); span = y1 - y0 + 200
        y = y0 - 100 + ((v * span + t * 2300 * sp) % span)
        cr.move_to(x, y); cr.line_to(x - 14 * sp, y + 70 * sp)
        cr.set_source_rgba(.85, .9, .95, .35 * dim); cr.set_line_width(2.5); cr.stroke()
    # drops on the glass, sliding down with trails
    for u, v, r, sp in BEADS:
        x = x0 + u * (x1 - x0); span = y1 - y0
        y = y0 + ((v * span + t * 260 * sp) % span)
        cr.move_to(x, y - 90 * sp * 3); cr.line_to(x, y)
        cr.set_source_rgba(.8, .86, .92, .22); cr.set_line_width(r * .5); cr.stroke()
        ellipse(cr, x, y, r * .8, r); cr.set_source_rgba(.25, .3, .36, .55); cr.fill()
        ellipse(cr, x - r * .25, y - r * .35, r * .28, r * .3); cr.set_source_rgba(1, 1, 1, .8); cr.fill()
    # fog on the inside of the glass
    g = cairo.LinearGradient(0, y1 - 300, 0, y1)
    g.add_color_stop_rgba(0, .8, .82, .85, 0); g.add_color_stop_rgba(1, .8, .82, .85, .35)
    cr.rectangle(x0 - 50, y0, x1 - x0 + 100, y1 - y0 + 50); cr.set_source(g); cr.fill()
    cr.restore()

def car(cr, t):
    # headliner
    g = cairo.RadialGradient(560, 420, 80, 540, 900, 1400)
    g.add_color_stop_rgb(0, .42, .43, .45); g.add_color_stop_rgb(1, .17, .18, .19)
    cr.rectangle(-300, -300, W + 600, H + 600); cr.set_source(g); cr.fill()
    cr.move_to(-80, 300); cr.curve_to(300, 220, 600, 260, 800, 380)
    cr.set_source_rgba(0, 0, 0, .2); cr.set_line_width(6); cr.stroke()
    # rear passenger window far left, behind his head
    RW = [(-120, 760), (150, 700), (190, 1250), (-120, 1330)]
    rainy_glass(cr, RW, t + 3, -120, 190, 700, 1330, dim=.8)
    poly(cr, RW); ink(cr, 14, "#1a1b1d")
    # C-pillar between rear window and headliner
    poly(cr, [(150, 700), (230, 690), (270, 1260), (190, 1250)]); fill_ink(cr, "#5e6166", 6)
    # main side window
    WIN = [(800, 440), (1240, 330), (1240, 1560), (880, 1600), (850, 1150)]
    rainy_glass(cr, WIN, t, 800, 1240, 330, 1600)
    poly(cr, WIN); ink(cr, 18, "#151617")  # rubber seal
    # B-pillar trim + seatbelt anchor
    poly(cr, [(770, 410), (1240, 290), (1240, 335), (805, 450), (848, 1150), (880, 1610), (835, 1630), (800, 1160)])
    fill_ink(cr, "#8b8e93", 6)
    rrect(cr, 800, 1060, 70, 110, 16); fill_ink(cr, "#4a4c50", 6)
    rrect(cr, 815, 1090, 40, 55, 6); fill(cr, "#222325")
    # door top under the window
    poly(cr, [(830, 1640), (1240, 1580), (1240, 2100), (780, 2100)]); fill_ink(cr, "#3a3c40", 8)
    cr.move_to(840, 1700); cr.line_to(1240, 1650); ink(cr, 5, "#26272a")
    # dome light
    rrect(cr, 300, 150, 200, 90, 30); fill_ink(cr, "#9a9da2", 6)
    rrect(cr, 330, 170, 140, 50, 18); fill(cr, "#d9dadc")
    # sun visor + label
    cr.save(); cr.translate(520, 30); cr.rotate(-0.06)
    rrect(cr, -560, -130, 960, 230, 40); fill_ink(cr, "#6c6f74", 8)
    rrect(cr, -90, 20, 460, 56, 8); fill_ink(cr, "#f2f0e6", 4)
    cr.rectangle(-90, 20, 460, 15); fill(cr, "#e8c02a")
    for k in range(4): cr.rectangle(-70, 44 + k * 7, 280 - k * 40, 3); fill(cr, "#333333", .7)
    cr.restore()
    # grab handle over the window
    cr.save(); cr.translate(660, 600); cr.rotate(-0.35)
    rrect(cr, -170, -70, 340, 140, 60); fill_ink(cr, "#4b4e53", 7)
    rrect(cr, -120, -25, 240, 50, 25); fill_ink(cr, "#2d2f33", 5)
    cr.restore()
    # headrest + seat back behind him
    rrect(cr, 150, 800, 480, 470, 120); fill_ink(cr, "#2b2c2f", 7)
    cr.move_to(170, 980); cr.line_to(610, 980); ink(cr, 4, "#1d1e20")
    rrect(cr, 30, 1300, 900, 900, 160); fill_ink(cr, "#26272a", 7)

# ---------------- character ----------------
SKIN, SKIN_D, SKIN_DD = "#5a3826", "#4a2d1e", "#2f1c12"
NAVY, LINING = "#1f2d55", "#b8bcc3"

def torso(cr):
    cr.move_to(-80, H + 60); cr.curve_to(-60, 1520, 110, 1410, 290, 1370)
    cr.line_to(710, 1370); cr.curve_to(900, 1400, 1010, 1550, 1050, H + 60); cr.close_path()
    fill_ink(cr, "#1b1c20", 9)  # jacket
    poly(cr, [(310, 1380), (680, 1380), (620, H + 60), (370, H + 60)]); fill_ink(cr, NAVY, 7)  # hoodie
    cr.move_to(320, 1420); cr.line_to(280, H + 60); ink(cr, 6, "#555a60")  # zipper
    # seatbelt from the pillar anchor across the chest
    poly(cr, [(805, 1120), (865, 1135), (390, H + 60), (255, H + 60)]); fill_ink(cr, "#8b8e93", 7)
    for k in range(5):
        cr.move_to(760 - k * 95, 1250 + k * 140); cr.line_to(820 - k * 95, 1262 + k * 140)
        cr.set_source_rgba(0, 0, 0, .12); cr.set_line_width(3); cr.stroke()

def head(cr, i, t, ts, E):
    m = mouth[i]
    bob = math.sin(t * 7.3) * 6 * m + math.sin(t * 1.3) * 4
    nod = math.sin(max(0, min(1, (ts - 49.45) / .45)) * math.pi) * 18
    shake_no = math.sin(t * 9) * 10 * max(0, min(1, (ts - 22.9) / .3)) * (ts < 24.4)  # head shake on "never thought"
    tilt = math.sin(t * .9) * .03 + (m - .3) * .02 - E["tilt_up"] * .05
    yaw = E["yaw"] * 22 + shake_no
    cr.save()
    cr.translate(495, 960 + bob - E["tilt_up"] * 30 + nod); cr.rotate(tilt)
    # hood back
    cr.move_to(-335, 470); cr.curve_to(-390, 80, -335, -335, 0, -375)
    cr.curve_to(335, -335, 395, 80, 345, 470); cr.close_path(); fill_ink(cr, NAVY, 9)
    # lining
    cr.move_to(-285, 430); cr.curve_to(-325, 50, -275, -295, 0, -315)
    cr.curve_to(275, -295, 335, 50, 305, 430); cr.close_path(); fill_ink(cr, LINING, 6)
    g = cairo.RadialGradient(0, 0, 150, 0, 0, 340)
    g.add_color_stop_rgba(0, 0, 0, 0, .45); g.add_color_stop_rgba(1, 0, 0, 0, 0)
    cr.move_to(-285, 430); cr.curve_to(-325, 50, -275, -295, 0, -315)
    cr.curve_to(275, -295, 335, 50, 305, 430); cr.close_path(); cr.set_source(g); cr.fill()
    # neck: short, in shadow, inside the hood
    poly(cr, [(-90, 230), (90, 230), (100, 420), (-100, 420)]); fill(cr, SKIN_DD)
    cr.move_to(-110, 380); cr.curve_to(-50, 430, 50, 430, 110, 380); cr.line_to(110, 470); cr.line_to(-110, 470); cr.close_path()
    fill_ink(cr, "#1c1c1c", 6)
    # hood front edges wrap in close under the chin and cross at the chest
    for s in (-1, 1):
        cr.move_to(s * 305, 300); cr.curve_to(s * 280, 380, s * 170, 400, s * 60, 430)
        cr.line_to(s * -40, 560); cr.line_to(s * 140, 560); cr.curve_to(s * 260, 520, s * 345, 450, s * 350, 300); cr.close_path()
        fill_ink(cr, NAVY, 7)
        cr.move_to(s * 296, 310); cr.curve_to(s * 270, 385, s * 165, 405, s * 55, 438)
        cr.set_source_rgba(*hexc(LINING)); cr.set_line_width(16); cr.stroke()
        cr.move_to(s * 60, 500); cr.curve_to(s * 72, 600, s * 52, 680, s * 68, 760); ink(cr, 7, "#d9dbe0")
    # ears
    for s in (-1, 1): ellipse(cr, s * 222 + yaw * .3, 10, 30, 50); fill_ink(cr, "#4f3121", 6)
    # face
    def face_path():
        cr.move_to(-215, -80); cr.curve_to(-225, -270, 225, -270, 215, -80)
        cr.curve_to(230, 120, 160, 300, 0, 320); cr.curve_to(-160, 300, -230, 120, -215, -80); cr.close_path()
    face_path(); fill_ink(cr, SKIN, 8)
    # hairline
    cr.move_to(-215, -120); cr.curve_to(-170, -250, 170, -250, 215, -120)
    cr.curve_to(150, -175, -150, -175, -215, -120); cr.close_path(); fill(cr, "#151110")
    # cheek shadow
    face_path(); cr.save(); cr.clip()
    ellipse(cr, 0, 330, 260, 90); cr.set_source_rgba(0, 0, 0, .12); cr.fill(); cr.restore()

    # ---- eyes ----
    ey = -40; wide = E["wide"]; lid = E["lid"]
    blink = (t % 3.9) < .09 and lid < .9
    if blink: lid = 1
    for s in (-1, 1):
        ex = s * 95 + yaw
        rx, ry = 44 + 6 * wide, 34 + 12 * wide + 4 * E["look_up"]
        if lid > .92:
            cr.move_to(ex - 40, ey + 4); cr.curve_to(ex - 15, ey + 22 - 30 * (E["curve"] > .5), ex + 15, ey + 22 - 30 * (E["curve"] > .5), ex + 40, ey + 4)
            ink(cr, 7)
        else:
            ellipse(cr, ex, ey, rx, ry); fill(cr, "#ffffff")
            cr.save(); ellipse(cr, ex, ey, rx, ry); cr.clip()
            px = ex + yaw * .3 + math.sin(t * .7) * 3
            py = ey - 20 * E["look_up"] + 14 * E["look_down"] + 4
            pr = 17 - 4 * wide
            ellipse(cr, px, py, pr, pr + 2); fill(cr, "#1a0f0a")
            ellipse(cr, px + 6, py - 7, 5 + 2 * E["gloss"], 5 + 2 * E["gloss"]); fill(cr, "#ffffff")
            if E["gloss"] > .1:  # watery eyes
                ellipse(cr, px - 7, py + 8, 3, 3); fill(cr, "#ffffff", E["gloss"])
                cr.rectangle(ex - rx, ey + ry * .45, 2 * rx, ry); cr.set_source_rgba(.6, .8, 1, .35 * E["gloss"]); cr.fill()
            # upper lid comes down
            lid_y = ey - ry + 2 * ry * lid * .85
            cr.rectangle(ex - rx - 2, ey - ry - 2, 2 * rx + 4, lid_y - (ey - ry) + 2); fill(cr, SKIN_D)
            cr.restore()
            if lid > .15:
                cr.new_path(); cr.move_to(ex - rx * .95, lid_y); cr.line_to(ex + rx * .95, lid_y); ink(cr, 6)
            cr.new_path(); ellipse(cr, ex, ey, rx, ry); ink(cr, 5)
        # brows
        by = ey - 66 - 24 * E["brow_up"] - 10 * wide
        inner = s * 15 + ex - s * 55 * 0  # unused
        x_in, x_out = ex - s * 52, ex + s * 52
        y_in = by - 34 * E["brow_in"] + 26 * E["furrow"]
        y_out = by + 14 * E["brow_in"] - 8 * E["furrow"]
        cr.move_to(x_in, y_in); cr.curve_to(x_in + s * 30, y_in - 14, x_out - s * 25, y_out - 14, x_out, y_out)
        ink(cr, 13, "#120b08")
    # furrow lines between brows
    if E["furrow"] > .3 or E["brow_in"] > .7:
        a = max(E["furrow"], E["brow_in"] - .4)
        for s in (-1, 1):
            cr.move_to(s * 12 + yaw, ey - 95); cr.line_to(s * 18 + yaw, ey - 70)
            cr.set_source_rgba(.17, .1, .07, a); cr.set_line_width(4); cr.stroke()
    # glasses
    for s in (-1, 1):
        gx = s * 95 + yaw * .9
        rrect(cr, gx - 82, ey - 52, 164, 106, 22)
        cr.set_source_rgba(.85, .92, 1, .12); cr.fill_preserve(); ink(cr, 13, "#0c0c0c")
        cr.move_to(gx - 58, ey - 38); cr.line_to(gx - 25, ey - 38)
        cr.set_source_rgba(1, 1, 1, .5); cr.set_line_width(6); cr.stroke()
    cr.move_to(-13 + yaw, ey - 10); cr.curve_to(-5 + yaw, ey - 22, 5 + yaw, ey - 22, 13 + yaw, ey - 10); ink(cr, 11, "#0c0c0c")
    cr.move_to(-177 + yaw, ey - 20); cr.line_to(-222, ey - 10); ink(cr, 11, "#0c0c0c")
    cr.move_to(177 + yaw, ey - 20); cr.line_to(222, ey - 10); ink(cr, 11, "#0c0c0c")
    # nose
    nx = yaw * 1.1
    cr.move_to(nx - 10, 20); cr.curve_to(nx - 30, 70, nx - 55, 95, nx - 40, 110); cr.curve_to(nx - 20, 125, nx + 20, 125, nx + 40, 110)
    cr.curve_to(nx + 55, 95, nx + 30, 70, nx + 10, 20); fill(cr, SKIN_D)
    for s in (-1, 1): ellipse(cr, nx + s * 22, 108, 11, 7); fill(cr, "#26160e")

    # ---- mouth ----
    mx, my = yaw * 1.1, 195
    c = E["curve"]; trem = E["tremble"] * math.sin(t * 38) * 3
    corner = -c * 36  # corners down when frowning
    if m < 0.08:
        w = 55 + 10 * max(0, c)
        cr.move_to(mx - w, my + corner); cr.curve_to(mx - 20, my - c * 16 + trem, mx + 20, my - c * 16 - trem, mx + w, my + corner)
        ink(cr, 8, "#2a120a")
        if E["tremble"] > .3:  # pouty bottom lip
            cr.move_to(mx - 35, my + 14 + trem); cr.curve_to(mx - 10, my + 30, mx + 10, my + 30, mx + 35, my + 14 - trem)
            ink(cr, 5, "#3a1c12")
    else:
        w = 58 + 10 * m + 14 * max(0, c)
        h = 12 + 64 * m + 10 * max(0, c)
        def mpath():
            cr.move_to(mx - w, my + corner * .6 - 6)
            cr.curve_to(mx - w * .5, my - 16 - c * 6, mx + w * .5, my - 16 - c * 6, mx + w, my + corner * .6 - 6)
            cr.curve_to(mx + w * .8, my + h + c * 10 + trem, mx - w * .8, my + h + c * 10 - trem, mx - w, my + corner * .6 - 6)
            cr.close_path()
        mpath(); fill_ink(cr, "#3b0d0d", 7)
        cr.save(); mpath(); cr.clip()
        cr.rectangle(mx - w, my - 24, 2 * w, 14 + 8 * m + 8 * max(0, c)); fill(cr, "#f4f1ea")
        ellipse(cr, mx, my + h * .9, w * .55, h * .35); fill(cr, "#b7454a")
        cr.restore()
    cr.move_to(-60, 292); cr.curve_to(-20, 305, 20, 305, 60, 292); ink(cr, 4, "#3a2316")
    cr.restore()

# ---------------- frame ----------------
def intensity_at(ts):  # more shake when it gets dramatic
    if 22.0 <= ts <= 25.2 or 38.2 <= ts <= 45.6: return 1.25
    if 47.3 <= ts: return .8
    return 1.0

def frame(i):
    t = i / FPS; ts = src_frames[i]; E = expr_at(ts)
    surf = cairo.ImageSurface(cairo.FORMAT_RGB24, W, H); cr = cairo.Context(surf)
    cr.set_line_join(cairo.LINE_JOIN_ROUND); cr.set_line_cap(cairo.LINE_CAP_ROUND)
    z, kick = zoom_at(ts)
    x, y, r = shake(i, ts, kick, intensity_at(ts))
    zoom = 1.09 * z
    # zoom on his face; as it tightens the face is pulled to the middle of the frame
    ax, ay = 495, 930 - E["tilt_up"] * 30
    k = min(1, (z - 1) / .8)
    tx, ty = ax + (540 - ax) * k, ay + (880 - ay) * k
    cr.translate(tx + x, ty + y); cr.rotate(r); cr.scale(zoom, zoom); cr.translate(-ax, -ay)
    cr.save(); cr.translate(x * .25, y * .25)  # the car moves a bit more than he does
    car(cr, t)
    cr.restore()
    torso(cr)
    head(cr, i, t, ts, E)
    cr.identity_matrix()
    g = cairo.RadialGradient(W / 2, H / 2, 650, W / 2, H / 2, 1250)
    g.add_color_stop_rgba(0, 0, 0, 0, 0); g.add_color_stop_rgba(1, 0, 0, 0, .4)
    cr.rectangle(0, 0, W, H); cr.set_source(g); cr.fill()
    return surf

if PREVIEW:
    for tt in map(float, sys.argv[4].split(",")):
        frame(int(tt * FPS)).write_to_png(f"{S}/p2_{tt:05.1f}.png")
    print("total", TOTAL); sys.exit()

parts = "".join(f"[1:a]atrim={a}:{b},asetpts=PTS-STARTPTS,afade=t=in:d=0.02,afade=t=out:st={b - a - 0.03:.3f}:d=0.03[a{k}];"
                for k, (a, b) in enumerate(KEEP))
graph = parts + "".join(f"[a{k}]" for k in range(len(KEEP))) + f"concat=n={len(KEEP)}:v=0:a=1,apad=pad_dur=0.6,loudnorm=I=-14:TP=-1.5[a]"
enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgra", "-s", f"{W}x{H}",
                        "-r", str(FPS), "-i", "-", "-i", SRC, "-filter_complex", graph, "-map", "0:v", "-map", "[a]",
                        "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
                        "-c:a", "aac", "-b:a", "192k", "-t", f"{TOTAL:.3f}", "-movflags", "+faststart", OUT],
                       stdin=subprocess.PIPE)
for i in range(NF):
    enc.stdin.write(bytes(frame(i).get_data()))
enc.stdin.close(); enc.wait()
print("done", OUT, TOTAL)
