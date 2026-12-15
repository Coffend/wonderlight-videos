import math, random, numpy as np, cv2
from lib import *
from lib3d import *

MOOD = 'upbeat'; MUSIC_VOL = 0.2
SAME_VIEW = {2}   # shot 2 continues shot 1's cutaway view
SFX = [(5, 1, 'boom')]   # boom on the 2nd caption of scene 5
SFX_VOL = 0.55
ST = SERIES['how-it-works']
SKY = gradient([(0, '#5ec8ff'), (0.55, '#bfe9ff'), (1, '#e9f8ff')])
DEEP = gradient([(0, '#1a1033'), (1, '#3b1d4f')])
POP = gradient([(0, '#ff7eb6'), (1, '#ffd0e4')])
LAVA, LAVA2 = hexc('#ff6a1a'), hexc('#ffc23a')

def volcano_mesh(seed=3):
    m = lathe([(3.0, 0), (2.3, 0.55), (1.5, 1.25), (0.8, 1.95), (0.55, 2.05), (0.32, 1.8)], 11, (0, 0, 0), seed, 0.07, cap_top=True)
    def col(p):
        r = math.hypot(p[0], p[2])
        if p[1] < 0.45: return hexc('#56c26a')
        if p[1] < 1.2: return hexc('#9a6b44')
        if r < 0.45 and p[1] < 1.9: return LAVA
        return hexc('#5b4a48')
    m.paint(col); cen = m.v[m.f].mean(1)
    m.e = (np.hypot(cen[:, 0], cen[:, 2]) < 0.45) & (cen[:, 1] < 1.9)
    return m
VOLC = volcano_mesh()
ISLAND = grid(10, 10, 9, 9, lambda x, z: max(-0.05, 0.25 * (1 - math.hypot(x, z) / 4.2)),
              lambda p: hexc('#f2d58a') if p[1] < 0.06 else hexc('#62cf72'), seed=4)
TREES = [obj(tree(i, 0.9), (3.4 * math.cos(a), 0.05, 3.4 * math.sin(a)), (0, a, 0))
         for i, a in enumerate([0.3, 1.1, 1.9, 2.6, 3.6, 4.4, 5.2])]
def sea(t):
    return grid(18, 18, 90, 90, lambda x, z: 0.06 * math.sin(x * 0.9 + t * 2.2) + 0.05 * math.cos(z * 1.1 + t * 1.7) - 0.08,
                lambda p: hexc('#2fb3d6') if p[1] > -0.08 else hexc('#1f97c4'), seed=9)

HORIZON = (238, 249, 255)
PALMS = [obj(palm(i, 0.85), (3.6 * math.cos(a), 0.02, 3.6 * math.sin(a)), (0, a * 2.3, 0)) for i, a in enumerate([0.7, 2.2, 4.0, 5.6])]
BUSHES = [obj(bush(i, 0.9), (2.6 * math.cos(a), 0.1, 2.6 * math.sin(a))) for i, a in enumerate([0.1, 1.5, 2.9, 3.3, 4.8, 6.0])]
ROCKS = [obj(rock(hexc('#8b7d76'), 70 + i, 0.22, 0, 0.3), (3.0 * math.cos(a), 0.12, 3.0 * math.sin(a))) for i, a in enumerate([0.5, 1.8, 3.1, 4.6, 5.3])]
FAR = [obj(far_island(80 + i, s), (x, -0.1, z), (0, i, 0), casts=False) for i, (x, z, s) in enumerate([(-16, -26, 1.4), (14, -30, 1.8), (26, -12, 1.0), (-28, -8, 1.1)])]
CLOUDS = [(cloud(90 + i, s), x, y, z) for i, (x, y, z, s) in enumerate([(-9, 7.5, -18, 1.6), (7, 9, -22, 2.0), (15, 6.5, -14, 1.2), (-18, 9.5, -25, 2.2), (2, 11, -30, 2.4)])]

def island_scene(fr, cam, t, extra=()):
    fr[:] = sun_sky(sun=(830, 330))
    cl = [obj(c, (x + t * 0.35, y, z), casts=False) for c, x, y, z in CLOUDS]
    render(fr, cam, [obj(sea(t), casts=False), obj(ISLAND), obj(VOLC, (0, 0.05, 0))] + TREES + PALMS + BUSHES + ROCKS + FAR + cl + list(extra),
           fog=(HORIZON, 14, 60))
    birds_2d(fr, t, 3, 4, 430)

def s0(t):
    fr = SKY.copy(); k = ease(t / 1.2)
    cam = Cam(orbit((0, 1.0, 0), lerp(14, 9.5, k), lerp(-35, 10, k), lerp(28, 16, k)), (0, 1.1, 0))
    island_scene(fr, cam, t)
    smoke_column(fr, cam, (0, 2.0, 0), t + 3, rate=4, life=2.4, rise=0.9, grow=0.45, r0=0.22, col=(236, 236, 242), alpha=0.7, drift=(0.3, 0, 0), seed=1)
    header(fr, ST['label'], clamp(t / 0.3))
    pop(fr, text_layer('Why do some volcanoes', 70, (255, 255, 255), FB, stroke=8, scol=(20, 30, 60), maxw=1040), 540, 1330, t, 0.3)
    pop(fr, text_layer('EXPLODE?', 165, LAVA2, FB, stroke=12, scol=(90, 25, 10)), 540, 1520, t, 0.8, 0.45)
    return fr


# ---------- cutaway diorama (s1, s2, s4): volcano + ground sliced at z = 0 ----------
# Everything sits on the cut plane z = 0, so the pipe always lines up with the crater.
TOP = 1.0                     # ground surface height
VS = 0.95                     # volcano scale
CRATER_Y = TOP + 1.8 * VS     # crater floor height
CHAMBER_Y = -1.0
LAYERS = [('#62cf72', 0.22), ('#a8744a', 0.75), ('#7d5136', 0.9), ('#4d3a3a', 1.1), ('#3a2b2f', 1.4), ('#2b2026', 2.2)]
CUT_FACE = hexc('#5e3a2c')

def half_volcano():
    prof = [(3.0, 0), (2.3, 0.55), (1.5, 1.25), (0.8, 1.95), (0.55, 2.05), (0.32, 1.8)]
    n = 7; v, f = [], []
    for r, y in prof:
        for i in range(n + 1):
            a = math.pi + math.pi * i / n            # back half only (z <= 0)
            v.append((r * math.cos(a), y, r * math.sin(a)))
    for k in range(len(prof) - 1):
        for i in range(n):
            a = k * (n + 1) + i; b = a + 1; c = a + n + 1; d = c + 1
            f += [(a, b, d), (a, d, c)]
    shell = Mesh(v, f, (0, 0, 0)).jitter(0.04, 5)
    for i, p in enumerate(shell.v):                  # keep the cut edge flat
        if abs(p[2]) < 0.06: shell.v[i][2] = 0.0
    shell.orient()
    def col(p):
        if p[1] < 0.45: return hexc('#56c26a')
        if p[1] < 1.2: return hexc('#9a6b44')
        return hexc('#5b4a48')
    shell.paint(col)
    # flat cut face: the profile outline at z = 0
    outline = [(-r, y) for r, y in prof] + [(r, y) for r, y in reversed(prof)]
    fv = [(x, y, 0.0) for x, y in outline]; cen = (0, 1.0, 0)
    fv.append(cen); ci = len(fv) - 1
    ff = [(ci, i, (i + 1) % len(outline)) for i in range(len(outline))]
    face = Mesh(fv, ff, CUT_FACE)
    for i, (a, b, c) in enumerate(face.f):          # face looks toward +z (camera)
        nrm = np.cross(face.v[b] - face.v[a], face.v[c] - face.v[a])
        if nrm[2] < 0: face.f[i] = (a, c, b)
    return merge(shell, face)
HALF_VOLC = xform(half_volcano(), scale=VS)

def ground_slab():
    objs, y = [], TOP
    for col, h in LAYERS:
        objs.append(obj(box(hexc(col), 6.4, h, 3.4), (0, y - h / 2, -1.7))); y -= h
    return objs, y
CHAMBER = rock(LAVA, 21, 1.0, 1, 0.12)
TOP_DECOR = [obj(tree(i, 0.7), (x, TOP, z)) for i, (x, z) in enumerate([(-2.6, -0.6), (2.5, -1.2), (-1.9, -2.6), (2.9, -2.8)])] + \
            [obj(bush(i, 0.7), (x, TOP, z)) for i, (x, z) in enumerate([(-2.9, -1.8), (1.8, -0.4), (2.2, -2.2)])]
for i in range(len(CHAMBER.c)): CHAMBER.c[i] = LAVA if i % 3 else LAVA2
CHAMBER.e[:] = True

PIPE = cylinder(LAVA, 0.17, 1.0, 10)
for _i in range(len(PIPE.c)): PIPE.c[_i] = LAVA if _i % 2 else LAVA2
PIPE.e[:] = True
def magma_box(y0, y1, w=0.34):
    return obj(PIPE, (0, y0, 0), (0, 0, 0), (w / 0.34, max(0.001, y1 - y0), w / 0.34), casts=False)

def cutaway(fr, t, chamber=1.0, pipe=0.0, extra=(), push=0.0):
    """Steady front view of the cutaway. push 0..1 = slow dolly-in."""
    tgt = (0.15, 0.35, -0.6)
    cam = Cam(orbit(tgt, lerp(12.2, 11.2, push), 22, 13), tgt, fov=50)
    objs, bottom = ground_slab()
    objs += TOP_DECOR
    objs.append(obj(HALF_VOLC, (0, TOP, 0)))
    objs.append(obj(CHAMBER, (0, CHAMBER_Y, 0), (0, 0, 0), (1.7 * chamber, 0.7 * chamber, 0.28), casts=False))
    if pipe > 0:
        y0 = CHAMBER_Y + 0.4; objs.append(magma_box(y0, lerp(y0, CRATER_Y, pipe)))
        if pipe >= 1: objs.append(obj(xform(icosphere(LAVA2, 1, 1.0), scale=(0.3, 0.12, 0.3)), (0, CRATER_Y, 0), casts=False))
    objs += list(extra)
    render(fr, cam, objs)
    return cam

def blob(i, r, y):
    b = rock(LAVA2 if i % 2 else LAVA, 30 + i, r, 0, 0.25); b.e[:] = True
    return obj(b, (0, y, 0.12), (0, 0, 0), 1.0, casts=False)

def s1(t, TM):
    fr = DEEP.copy(); motes(fr, t, 1, 45, (255, 150, 70))
    pulse = max(0.01, bounce((t - 0.4) / 0.9)) * (1 + 0.035 * math.sin(t * 5))
    cam = cutaway(fr, t, chamber=pulse, push=ease(t / TM['dur']) * 0.5)
    glow_at(fr, cam, (0, CHAMBER_Y, 0.3), 110, (255, 120, 40), 0.55 * ease((t - 0.8) / 1.5))
    header(fr, ST['label']); kinetic_captions(fr, t, TM); return fr

def s2(t, TM):
    fr = DEEP.copy(); motes(fr, t, 2, 45, (255, 150, 70))
    pipe = ease((t - 0.3) / 1.6)
    y0 = CHAMBER_Y + 0.4; top = lerp(y0, CRATER_Y, pipe)
    blobs = [blob(i, 0.13, y0 + ((t * 0.5 + i / 5) % 1.0) * (top - y0)) for i in range(5)] if pipe > 0.15 else []
    cam = cutaway(fr, t, 1.0 + 0.03 * math.sin(t * 5), pipe, blobs, push=0.5 + 0.25 * ease(t / TM['dur']))
    if t > TM['caps'][-1][1]:
        a = ease((t - TM['caps'][-1][1]) / 0.3)
        for dy in (0, 70, 140):
            p0 = (860, int(1110 - dy - 40 * a)); cv2.arrowedLine(fr, (860, 1110 - dy + 40), p0, (255, 200, 90), 10, L, tipLength=0.5)
    header(fr, ST['label']); kinetic_captions(fr, t, TM); return fr

BOTTLE = merge(lathe([(0.55, 0), (0.6, 0.15), (0.6, 1.3), (0.35, 1.7), (0.2, 1.95), (0.2, 2.15)], 10, hexc('#4cc47a')),
               xform(cylinder(hexc('#ff4d5e'), 0.24, 0.18, 10), (0, 2.12, 0)),
               lathe([(0.625, 0.5), (0.625, 1.0)], 10, hexc('#ffffff'), cap_bottom=False, cap_top=False))
TABLE = box(hexc('#ffc2da'), 30, 0.24, 30)
def s3(t, TM):
    fr = POP.copy()
    shake = (0.16 * math.sin(t * 13) + 0.05 * math.sin(t * 21 + 1)) * ease((t - 0.4) / 0.4) * (1 - ease((t - 2.7) / 0.5))
    cam = Cam((0, 1.25, 6.4), (0, 1.05, 0))
    s = lerp(0.88, 1.0, ease(t / 0.4))
    motes(fr, t, 5, 30, (255, 235, 245), True, (6, 16))
    bot = obj(BOTTLE, (0, 0, 0), (0, t * 1.5, shake), s * 1.25)
    render(fr, cam, [obj(TABLE, (0, -0.12, 0)), bot])
    # fizz seen through the glass: soft bubbles drawn only inside the bottle's silhouette
    mask = np.zeros_like(fr); render(mask, cam, [(lathe([(0.5, 0.2), (0.52, 1.25), (0.28, 1.65)], 10, (255, 255, 255)), (0, 0, 0), (0, t * 1.5, shake), s * 1.25, False)], ambient=1, diffuse=0, shadows=False)
    inside = (mask[:, :, 0] > 128) & (fr[:, :, 1].astype(int) > fr[:, :, 0].astype(int) + 25)
    fizz = fr.copy(); rng = random.Random(4)
    for i in range(26):
        ph = rng.random(); p = ((t * 0.7 + ph) % 1.0); x = rng.uniform(-0.38, 0.38)
        r3 = (0.035 + 0.04 * rng.random()) * (0.6 + 0.6 * p)
        ang = shake; px, py = x * math.cos(ang) - (0.25 + p * 1.3) * math.sin(ang), x * math.sin(ang) + (0.25 + p * 1.3) * math.cos(ang)
        c = cam.project(np.array([[px * s * 1.25, py * s * 1.25, 0.62]], np.float32))[0]
        rp = max(2, int(cam.f * r3 * s * 1.25 / c[2]))
        cv2.circle(fizz, (int(c[0]), int(c[1])), rp, (225, 255, 235), 3, L)
        cv2.circle(fizz, (int(c[0] - rp * 0.3), int(c[1] - rp * 0.3)), max(1, rp // 3), (255, 255, 255), -1, L)
    fr[inside] = (fr[inside] * 0.35 + fizz[inside] * 0.65).astype(np.uint8)
    if 0.3 < t < 2.9:
        for sgn in (-1, 1):
            for k in range(3):
                x = 540 + sgn * (330 + 30 * k); cv2.line(fr, (x, 700 + 60 * k), (x + sgn * 40, 680 + 60 * k), (255, 255, 255), 9, L)
    header(fr, ST['label']); kinetic_captions(fr, t, TM); return fr


def s4(t, TM):
    fr = DEEP.copy(); motes(fr, t, 4, 45, (255, 170, 90))
    y0 = CHAMBER_Y + 0.4; bubbles = []
    for i in range(6):
        p = (t * 0.32 + i / 6) % 1.0
        bb = icosphere((255, 240, 220), 1, 1.0); bb.e[:] = True
        bubbles.append(obj(bb, (0, y0 + p * (CRATER_Y - 0.25 - y0), 0.16), (0, 0, 0), (0.03 + 0.125 * p ** 1.3) * (0.4 if t < 0.3 else 1), casts=False))
    cam = cutaway(fr, t, 1.0, 1.0, bubbles, push=0.75 + 0.25 * ease(t / TM['dur']))
    def callout(txt, col, at3d, lx, ly, a):
        if a <= 0: return
        pt = cam.project(np.array([at3d], np.float32))[0]
        ov = fr.copy(); cv2.line(ov, (int(lx), int(ly)), (int(pt[0]), int(pt[1])), col, 5, L)
        cv2.circle(ov, (int(pt[0]), int(pt[1])), 9, col, -1, L); cv2.addWeighted(ov, a, fr, 1 - a, 0, fr)
        img = text_layer(txt, 48, col, FB, stroke=6, scol=(10, 10, 30))
        cx = clamp(lx, img.shape[1] / 2 + 24, W - img.shape[1] / 2 - 24)
        paste(fr, img, cx, ly - 52, a)
    callout('less pressure', (180, 220, 255), (-0.2, (CHAMBER_Y + CRATER_Y) / 2 + 0.6, 0.1), 250, 720, clamp((t - 0.5) / 0.3))
    callout('bigger bubbles', LAVA2, (0.2, CRATER_Y - 0.45, 0.16), 830, 460, clamp((t - 1.2) / 0.3))
    header(fr, ST['label']); kinetic_captions(fr, t, TM); return fr

random.seed(11)
CHUNKS = [(random.uniform(-1, 1), random.uniform(4.5, 7.5), random.uniform(-1, 1), random.uniform(0.12, 0.3), i) for i in range(22)]
def s5(t, TM):
    fr = SKY.copy(); tb = TM['caps'][-1][1]
    rumble = 0.11 * ease(t / tb) if t < tb else 0.18 * math.exp(-(t - tb) * 1.5)
    sh = rumble * np.array([math.sin(t * 9) + 0.5 * math.sin(t * 14 + 2), math.sin(t * 7 + 1) + 0.5 * math.sin(t * 12), 0])
    tgt_y = lerp(1.2, 1.6, ease((t - tb) / 0.6)) if t > tb else 1.2
    cam = Cam(orbit((0, 1.2, 0), lerp(8.9, 12.5, ease((t - tb) / 0.8)) if t > tb else lerp(10.5, 8.9, ease(t / tb)), 15, 10), np.array((0, tgt_y, 0)) + sh)
    extra = []
    if t > tb:
        d = t - tb
        for vx, vy, vz, r, i in CHUNKS:
            y = 2.0 + vy * d - 4.9 * d * d
            if y < 0: continue
            c = rock(LAVA if i % 2 else LAVA2, 40 + i, r, 0, 0.35); c.e[:] = True
            extra.append(obj(c, (vx * 2.2 * d, y, vz * 2.2 * d), (d * 5, d * 3, 0), casts=False))
        rng = random.Random(3)
        for k in range(int(d * 14)):                     # lava fountain keeps going
            rng.seed(500 + k); born = k / 14; a_ = d - born
            vx, vz, vy = rng.uniform(-0.7, 0.7), rng.uniform(-0.7, 0.7), rng.uniform(3.2, 5.0)
            y = 2.0 + vy * a_ - 4.9 * a_ * a_
            if y < 1.6: continue
            c = rock(LAVA if k % 2 else LAVA2, 140 + k % 9, rng.uniform(0.08, 0.16), 0, 0.35); c.e[:] = True
            extra.append(obj(c, (vx * a_, y, vz * a_), (a_ * 4, a_ * 3, 0), casts=False))
    island_scene(fr, cam, t, extra)
    if t < tb:
        smoke_column(fr, cam, (0, 2.05, 0), t, rate=3 + 4 * t / tb, life=1.6, rise=0.9, grow=0.35, r0=0.15, col=(200, 198, 205), alpha=0.6, seed=4)
        glow_at(fr, cam, (0, 2.1, 0), 110, (255, 140, 60), 0.25 + 0.45 * ease(t / tb) * (0.8 + 0.2 * math.sin(t * 9)))
    if t > tb:
        d = t - tb
        smoke_column(fr, cam, (0, 2.3, 0), d, rate=7, life=2.6, rise=1.9, grow=0.75, r0=0.45, col=(92, 86, 96), alpha=0.9,
                     drift=(0.35, 0, 0), seed=9, max_y=6.4)
        glow_at(fr, cam, (0, 2.15, 0), 170, (255, 150, 60), 0.35 + 0.55 * math.exp(-d * 1.5))
        fl = clamp(1 - (t - tb) / 0.25)
        if fl > 0: fr[:] = cv2.addWeighted(fr, 1 - 0.75 * fl, np.full_like(fr, 255), 0.75 * fl, 0)
        pop(fr, text_layer('BOOM!', 200, LAVA2, FB, stroke=12, scol=(90, 25, 10)), 540, 1450, t, tb + 0.08, 0.25)
    header(fr, ST['label'])
    kinetic_captions(fr, t, {'caps': [c for c in TM['caps'] if 'BOOM' not in c[0]], 'dur': TM['caps'][-1][1]})
    return fr

STAR = star4(hexc('#ffd88a'), 1.0, 0.35)
def s6(t):
    fr = gradient([(0, '#1b1450'), (1, '#3a2a7a')]); motes(fr, t, 6, 50, (255, 220, 150), True, (2, 6))
    cam = Cam((0, 0, 6), (0, 0, 0))
    render(fr, cam, [obj(STAR, (0, 1.05, 0), (0.25, t * 2.2, 0), 0.85 * bounce(t / 0.6))], ambient=0.7, diffuse=0.45, shadows=False)
    pop(fr, text_layer('Follow', 70, (255, 255, 255), FB), 540, 920, t, 0.2)
    pop(fr, text_layer('WHYZZLE', 160, (255, 214, 140), FB, stroke=8, scol=(30, 20, 60)), 540, 1060, t, 0.4)
    pop(fr, text_layer('for something new every day.', 56, (220, 220, 255), FM), 540, 1190, t, 0.7)
    return fr

def build(TM):
    return [s0, lambda t: s1(t, TM[1]), lambda t: s2(t, TM[2]), lambda t: s3(t, TM[3]),
            lambda t: s4(t, TM[4]), lambda t: s5(t, TM[5]), s6]
