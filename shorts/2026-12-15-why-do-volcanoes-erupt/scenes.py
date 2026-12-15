import math, random, numpy as np, cv2
from lib import *
from lib3d import *

MOOD = 'upbeat'; MUSIC_VOL = 0.2
SAME_VIEW = {2}   # shot 2 continues shot 1's cutaway view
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
    puffs = [obj(rock((230, 230, 235), 10 + i, 0.25 + 0.06 * i, 0, 0.3), (0.1 * math.sin(i), 2.2 + ((t * 0.6 + i * 0.35) % 1.4), 0), (0, t, 0),
                 0.7 + ((t * 0.6 + i * 0.35) % 1.4) * 0.6) for i in range(4)]
    island_scene(fr, cam, t, puffs)
    header(fr, ST['label'], clamp(t / 0.3))
    pop(fr, text_layer('Why do volcanoes', 88, (255, 255, 255), FB, stroke=8, scol=(20, 30, 60)), 540, 1330, t, 0.3)
    pop(fr, text_layer('ERUPT?', 230, LAVA2, FB, stroke=12, scol=(90, 25, 10)), 540, 1520, t, 0.8, 0.45)
    return fr


# ---------- cutaway diorama (s1, s2, s4): volcano + ground sliced at z = 0 ----------
# Everything sits on the cut plane z = 0, so the pipe always lines up with the crater.
TOP = 1.0                     # ground surface height
VS = 0.95                     # volcano scale
CRATER_Y = TOP + 1.8 * VS     # crater floor height
CHAMBER_Y = -1.0
LAYERS = [('#62cf72', 0.22), ('#a8744a', 0.75), ('#7d5136', 0.9), ('#4d3a3a', 1.1)]
CUT_FACE = hexc('#8e6247')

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

def magma_box(y0, y1, w=0.34):
    m = box(LAVA, w, 1, 0.12); m.e[:] = True
    return obj(m, (0, (y0 + y1) / 2, 0.03), (0, 0, 0), (1, max(0.001, y1 - y0), 1), casts=False)

def cutaway(fr, t, chamber=1.0, pipe=0.0, extra=(), push=0.0):
    """Steady front view of the cutaway. push 0..1 = slow dolly-in."""
    tgt = (0.15, 0.35, -0.6)
    cam = Cam(orbit(tgt, lerp(10.6, 9.4, push), 24, 13), tgt, fov=50)
    objs, bottom = ground_slab()
    objs += TOP_DECOR
    objs.append(obj(HALF_VOLC, (0, TOP, 0)))
    objs.append(obj(CHAMBER, (0, CHAMBER_Y, 0), (0, 0, 0), (1.7 * chamber, 0.7 * chamber, 0.28), casts=False))
    if pipe > 0:
        y0 = CHAMBER_Y + 0.4; objs.append(magma_box(y0, lerp(y0, CRATER_Y, pipe)))
        if pipe >= 1: objs.append(magma_box(CRATER_Y - 0.05, CRATER_Y + 0.08, 0.6))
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
    blobs = [blob(i, 0.2, y0 + ((t * 0.5 + i / 5) % 1.0) * (top - y0)) for i in range(5)] if pipe > 0.15 else []
    cam = cutaway(fr, t, 1.0 + 0.03 * math.sin(t * 5), pipe, blobs, push=0.5 + 0.25 * ease(t / TM['dur']))
    if t > TM['caps'][-1][1]:
        a = ease((t - TM['caps'][-1][1]) / 0.3)
        for dy in (0, 70, 140):
            p0 = (860, int(1110 - dy - 40 * a)); cv2.arrowedLine(fr, (860, 1110 - dy + 40), p0, (255, 200, 90), 10, L, tipLength=0.5)
    header(fr, ST['label']); kinetic_captions(fr, t, TM); return fr

BOTTLE = merge(lathe([(0.55, 0), (0.6, 0.15), (0.6, 1.3), (0.35, 1.7), (0.2, 1.95), (0.2, 2.15)], 10, hexc('#4cc47a')),
               xform(cylinder(hexc('#ff4d5e'), 0.24, 0.18, 10), (0, 2.12, 0)),
               lathe([(0.625, 0.5), (0.625, 1.0)], 10, hexc('#ffffff'), cap_bottom=False, cap_top=False))
TABLE = box(hexc('#ffb3d1'), 8, 0.24, 5)
def s3(t, TM):
    fr = POP.copy()
    shake = math.sin(t * 38) * 0.35 * clamp((t - 0.3) / 0.3) * (1 - clamp((t - 2.6) / 0.4))
    cam = Cam((0, 1.2, 5.2), (0, 1.0, 0))
    s = bounce(t / 0.6)
    motes(fr, t, 5, 30, (255, 235, 245), True, (6, 16))
    objs = [obj(TABLE, (0, -0.12, 0)), obj(BOTTLE, (0, 0, 0), (0, t * 1.5, shake), s * 1.25)]
    rng = random.Random(4)
    for i in range(18):
        ph = rng.random(); p = ((t * 0.9 + ph) % 1.0)
        bb = icosphere((255, 255, 255), 0, 0.06 + 0.05 * rng.random()); bb.e[:] = True
        objs.append(obj(bb, (rng.uniform(-0.4, 0.4) + shake * p * 2, 0.2 + p * 2.6, 0.75), (0, 0, 0), s, casts=False))
    render(fr, cam, objs)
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
        bubbles.append(obj(bb, (0, y0 + p * (CRATER_Y - y0), 0.16), (0, 0, 0), (0.04 + 0.16 * p ** 1.3) * (0.4 if t < 0.3 else 1), casts=False))
    cutaway(fr, t, 1.0, 1.0, bubbles, push=0.75 + 0.25 * ease(t / TM['dur']))
    if t > 0.5:
        paste(fr, text_layer('less pressure', 50, (180, 220, 255), FB, stroke=5, scol=(10, 10, 30)), 250, 960, clamp((t - 0.5) / 0.3))
        paste(fr, text_layer('bigger bubbles', 50, LAVA2, FB, stroke=5, scol=(10, 10, 30)), 840, 1020, clamp((t - 1.2) / 0.3))
    header(fr, ST['label']); kinetic_captions(fr, t, TM); return fr

random.seed(11)
CHUNKS = [(random.uniform(-1, 1), random.uniform(4.5, 7.5), random.uniform(-1, 1), random.uniform(0.12, 0.3), i) for i in range(22)]
def s5(t, TM):
    fr = SKY.copy(); tb = TM['caps'][-1][1]
    rumble = 0.05 * clamp(t / 1.5) if t < tb else 0.18 * math.exp(-(t - tb) * 1.5)
    cam = Cam(orbit((0, 1.2, 0), lerp(10, 12.5, ease((t - tb) / 0.8)) if t > tb else 10, 15, 10), (0, 1.6 if t > tb else 1.2, 0), shake=rumble, seed=int(t * 30))
    extra = []
    if t > tb:
        d = t - tb
        for vx, vy, vz, r, i in CHUNKS:
            y = 2.0 + vy * d - 4.9 * d * d
            if y < 0: continue
            c = rock(LAVA if i % 2 else LAVA2, 40 + i, r, 0, 0.35); c.e[:] = True
            extra.append(obj(c, (vx * 2.2 * d, y, vz * 2.2 * d), (d * 5, d * 3, 0)))
        for i in range(6):
            a = rock((90, 85, 95) if i % 2 else (130, 125, 135), 60 + i, 0.6, 1, 0.25)
            extra.append(obj(a, (0.5 * math.sin(i * 1.7), 2.3 + d * (1.3 + 0.25 * i), 0.5 * math.cos(i * 1.7)), (0, d, 0), (0.6 + d * 0.9) * bounce(d / 0.5)))
    island_scene(fr, cam, t, extra)
    if t > tb:
        glow_at(fr, cam, (0, 2.2, 0), 200, (255, 150, 60), 0.9 * math.exp(-(t - tb) * 1.2))
        fl = clamp(1 - (t - tb) / 0.25)
        if fl > 0: fr[:] = cv2.addWeighted(fr, 1 - 0.75 * fl, np.full_like(fr, 255), 0.75 * fl, 0)
        pop(fr, text_layer('BOOM!', 210, LAVA2, FB, stroke=12, scol=(90, 25, 10)), 540, 560, t, tb, 0.25)
    header(fr, ST['label'])
    kinetic_captions(fr, t, {'caps': [c for c in TM['caps'] if c[0] != 'BOOM!']})
    return fr

STAR = star4(hexc('#ffd88a'), 1.0, 0.35)
def s6(t):
    fr = gradient([(0, '#1b1450'), (1, '#3a2a7a')]); motes(fr, t, 6, 50, (255, 220, 150), True, (2, 6))
    cam = Cam((0, 0, 6), (0, 0, 0))
    render(fr, cam, [obj(STAR, (0, 1.75, 0), (0.25, t * 2.2, 0), 1.1 * bounce(t / 0.6))], ambient=0.7, diffuse=0.45, shadows=False)
    pop(fr, text_layer('Follow', 70, (255, 255, 255), FB), 540, 850, t, 0.2)
    pop(fr, text_layer('WHYZZLE', 160, (255, 214, 140), FB, stroke=8, scol=(30, 20, 60)), 540, 990, t, 0.4)
    pop(fr, text_layer('for something new every day.', 56, (220, 220, 255), FM), 540, 1120, t, 0.7)
    return fr

def build(TM):
    return [s0, lambda t: s1(t, TM[1]), lambda t: s2(t, TM[2]), lambda t: s3(t, TM[3]),
            lambda t: s4(t, TM[4]), lambda t: s5(t, TM[5]), s6]
