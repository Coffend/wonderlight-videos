import math, random, numpy as np, cv2
from lib import *
from lib3d import *

MOOD = 'upbeat'; MUSIC_VOL = 0.2
SAME_VIEW = set()
SFX = [(4, 0, 'whoosh'), (5, 1, 'pop')]
SFX_VOL = 0.45
ST = SERIES['space']

# hand-picked caption word groups (natural phrases) for chunks the auto-grouper splits awkwardly
import lib as _lib
_GROUPS = {
    "…and they're packed with iron!": ["and they're packed", "with iron!"],
    "…it rusts, like an old nail left out in the rain!": ["it rusts,", "like an old nail", "left out in the rain!"],
    "That's what happened to the iron on Mars…": ["That's what happened", "to the iron on Mars"],
    "…turning its rocks and dust a rusty red!": ["turning its rocks", "and dust", "a rusty red!"],
    "Then winds spread that fine, rusty dust all around the planet!": ["Then winds spread", "that fine,", "rusty dust", "all around", "the planet!"],
    "It even tints the sky a butterscotch color!": ["It even tints the sky", "a butterscotch color!"],
    "Here's the fun part: the red is often just skin-deep!": ["Here's the fun part:", "the red is often", "just skin-deep!"],
    "When a rover drilled into a rock, the powder inside was gray!": ["When a rover drilled", "into a rock,", "the powder inside", "was gray!"],
}
_auto = _lib._groups
def _groups(text, *a, **k):
    g = _GROUPS.get(text)
    if g:
        assert ' '.join(g) == text.replace('…', ' ').strip().replace('  ', ' '), text
        return [x.split() for x in g]
    return _auto(text, *a, **k)
_lib._groups = _groups


def nrm(v):
    v = np.array(v, float); return v / np.linalg.norm(v)


def smooth(x):
    x = clamp(x); return x * x * (3 - 2 * x)


# ---------- star field ----------
_rs = random.Random(24)
STARS = [(_rs.uniform(0, W), _rs.uniform(0, H), _rs.uniform(1.2, 3.4), _rs.uniform(0, 6.28)) for _ in range(180)]
def stars(fr, t):
    for x, y, r, ph in STARS:
        k = 0.55 + 0.45 * math.sin(t * 2.2 + ph)
        c = tuple(int(lerp(90, 255, k)) for _ in range(3))
        cv2.circle(fr, (int(x), int(y)), max(1, int(r * (0.8 + 0.3 * k))), c, -1, L)

SPACE = gradient([(0, '#06040e'), (0.6, '#170b26'), (1, '#2a1030')])


# ---------- Mars globe ----------
RUSTS = [hexc(h) for h in ('#c4532c', '#b04724', '#d26a3a', '#9c3e22', '#d97b48')]
GRAYS = [hexc(h) for h in ('#6b6866', '#5c5a5a', '#7a7672', '#625e5c')]

def mars_mesh():
    m = icosphere((0, 0, 0), 3, 1.0).jitter(0.008, 4).orient()
    cen = m.v[m.f].mean(1); rng = np.random.default_rng(2)
    red, gray, thr = [], [], []
    for i, p in enumerate(cen):
        d = nrm(p)
        n = math.sin(d[0] * 3.3 + 0.7) + math.sin(d[2] * 2.9 - 1.1) + 0.8 * math.sin(d[1] * 4.1 + d[0] * 2.2)
        if abs(d[1]) > 0.9:  c = (246, 240, 236)                       # polar caps
        elif n > 1.1:        c = hexc('#7d3520')                       # dark regions
        elif n < -0.9:       c = hexc('#e08a55')                       # bright dusty plains
        else:                c = RUSTS[rng.integers(len(RUSTS))]
        c = tuple(np.clip(np.array(c) * rng.uniform(0.94, 1.06), 0, 255))
        red.append(c)
        g = GRAYS[rng.integers(len(GRAYS))] if abs(d[1]) <= 0.9 else (240, 240, 240)
        gray.append(g)
        thr.append(0.5 * (1 - d @ nrm((0.5, 0.35, 0.8))) * 0.8 + rng.uniform(0, 0.2))
    m.c = np.array(red, np.float32)
    return m, np.array(red, np.float32), np.array(gray, np.float32), np.array(thr)
MARS, MARS_RED, MARS_GRAY, MARS_THR = mars_mesh()
PHOBOS = rock(hexc('#8a7468'), 12, 1.0, 1, 0.22)


def mars_obj(spin, pos, scale=1.0, colors=None):
    m = xform(MARS, rot=(0, spin, 0))
    if colors is not None: m.c = colors
    return obj(m, pos, (0, 0, 0.42), scale)          # tilted axis (~25°)


def s0(t):
    fr = SPACE.copy(); stars(fr, t)
    cam = Cam((0, 0, lerp(6.6, 6.0, ease(t / 2.6))), (0, 0, 0))
    render(fr, cam, [mars_obj(t * 0.35, (0, 0.47, 0), 1.0 * (0.85 + 0.15 * bounce(t / 0.7)))],
           ambient=0.42, diffuse=0.8, shadows=False)
    header(fr, ST['label'], clamp(t / 0.3))
    pop(fr, text_layer('Why is Mars', 76, (255, 255, 255), FB, stroke=8, scol=(30, 15, 40), maxw=1040), 540, 1335, t, 0.3)
    pop(fr, text_layer('RED?', 190, (255, 120, 70), FB, stroke=12, scol=(80, 20, 10)), 540, 1520, t, 0.8)
    return fr


# ---------- Mars landscape ----------
MSKY = [(0, '#b9785a'), (0.5, '#e2ad86'), (1, '#f1cfae')]
SKY_A = gradient(MSKY)
HAZE = (238, 200, 166)

def mground(flat_r=0.0, seed=3):
    rng = random.Random(seed)
    def h(x, z):
        r = math.hypot(x, z); k = smooth((r - flat_r) / 4) if flat_r else 1
        return k * (0.25 * math.sin(x * 0.35 + 1) * math.cos(z * 0.3) + 0.12 * math.sin(x * 1.1 + z * 0.7))
    def col(p):
        rng.seed(int((p[0] + 100) * 7) * 1000 + int((p[2] + 100) * 7))
        return tuple(np.clip(np.array(RUSTS[rng.randrange(len(RUSTS))]) * rng.uniform(0.92, 1.05) * (1.04 if p[1] > 0.1 else 1), 0, 255))
    return grid(60, 60, 80, 80, h, col, seed), h

def butte(seed, s):
    prof = [(2.3, -0.4), (2.0, 0.5), (1.75, 1.1), (1.6, 1.7), (1.45, 1.8)]
    m = lathe(prof, 9, (0, 0, 0), seed, 0.08)
    m.paint(lambda p: hexc('#a4482a') if p[1] > 1.6 else (hexc('#c0643a') if p[1] > 0.9 else hexc('#8f4226')))
    return xform(m, scale=s)

GROUND1, H1 = mground(0, 3)
BUTTES = [obj(butte(40 + i, s), (x, -0.3, z), (0, i, 0), casts=False)
          for i, (x, z, s) in enumerate([(-14, -30, 1.6), (10, -34, 2.2), (24, -22, 1.2), (-26, -18, 1.3), (2, -44, 2.6)])]
_rr = random.Random(9)
ROCKS1 = []
for i in range(26):
    x, z = _rr.uniform(-9, 9), _rr.uniform(-16, 3)
    if abs(x) < 1.4 and z > -1.5: continue
    r = _rr.uniform(0.12, 0.42)
    ROCKS1.append(obj(rock(RUSTS[i % 5], 60 + i, r, 0, 0.3), (x, H1(x, z) + r * 0.35, z)))

def hero_rock():
    m = rock((0, 0, 0), 7, 1.0, 1, 0.22)
    rng = np.random.default_rng(5); cen = m.v[m.f].mean(1)
    cols, flecks = [], []
    for i, p in enumerate(cen):
        if rng.random() < 0.14 and p[1] > -0.2 and p[2] > 0:
            cols.append((168, 174, 186)); flecks.append(i)
        else:
            cols.append(tuple(np.array(RUSTS[rng.integers(5)]) * 0.85))
    m.c = np.array(cols, np.float32)
    return m, cen[flecks]
HERO, FLECKS = hero_rock()
HERO_POS, HERO_S = (0.0, 0.0, 0.0), (0.8, 0.62, 0.72)
HERO_POS = (0.0, H1(0, 0) + 0.12, 0.0)

def callout(fr, cam, txt, col, at3d, lx, ly, a, size=52):
    """Label above (lx, ly); leader line from just below the label to the 3D point."""
    if a <= 0: return
    pt = cam.project(np.array([at3d], np.float32))[0]
    img = text_layer(txt, size, col, FB, stroke=6, scol=(20, 10, 20))
    cx = clamp(lx, img.shape[1] / 2 + 24, W - img.shape[1] / 2 - 24)
    hw, hh = img.shape[1] / 2, img.shape[0]
    sx, sy = (cx + hw + 6, ly - hh / 2 - 6) if pt[0] > cx + hw else (lx, ly)    # start beside the label, never through it
    ov = fr.copy(); cv2.line(ov, (int(sx), int(sy)), (int(pt[0]), int(pt[1])), col, 6, L)
    cv2.circle(ov, (int(pt[0]), int(pt[1])), 10, col, -1, L); cv2.addWeighted(ov, a, fr, 1 - a, 0, fr)
    paste(fr, img, cx, ly - img.shape[0] / 2 - 6, a)

def s1(t, TM):
    fr = SKY_A.copy(); add_glow(fr, 260, 430, 90, (255, 246, 225), 0.5); cv2.circle(fr, (260, 430), 34, (255, 250, 236), -1, L)
    cam = Cam((0, 1.55, lerp(5.6, 5.0, ease(t / TM['dur']))), (0, 0.45, -1.2))
    sc = 0.4 + 0.6 * bounce((t - 0.1) / 0.6)
    hero = obj(HERO, HERO_POS, (0, 0.4, 0), tuple(s * sc for s in HERO_S))
    render(fr, cam, [obj(GROUND1, casts=False)] + BUTTES + ROCKS1 + [hero], fog=(HAZE, 10, 45))
    ti = TM['caps'][1][1]
    if t > ti:
        a = clamp((t - ti) / 0.3)
        Rm = np.array(HERO_S)
        pts = []
        for j, f in enumerate(FLECKS[:12]):
            p3 = np.array(HERO_POS) + (f * Rm) @ np.array([[math.cos(0.4), 0, -math.sin(0.4)], [0, 1, 0], [math.sin(0.4), 0, math.cos(0.4)]])
            s2d = cam.project(np.array([p3], np.float32))[0]; pts.append(p3)
            tw = 0.5 + 0.5 * math.sin(t * 8 + j * 1.7)
            sparkle(fr, s2d[0], s2d[1], (12 + 16 * tw) * a, (255, 255, 240))
        best = max(pts, key=lambda p: p[1] - abs(p[0]) * 0.3)
        callout(fr, cam, 'IRON!', (255, 225, 120), tuple(best), 760, 560, a, 72)
    header(fr, ST['label']); kinetic_captions(fr, t, TM); return fr


# ---------- rusting nail ----------
STUDIO = gradient([(0, '#1e4f5c'), (0.6, '#3f8c94'), (1, '#8fcfc8')])
def wood(p):
    plank = int(math.floor(p[2] / 0.9))
    base = [hexc('#a8693f'), hexc('#bb7a49'), hexc('#9c5f38'), hexc('#b37344')][plank % 4]
    k = 0.85 + 0.15 * math.sin(p[0] * 2.3 + plank * 1.7)
    return tuple(c * k for c in base)
_tr = random.Random(6)
_tiles = []
for _pz in range(-12, 7):                       # planks along x, cut into short (0.8) segments
    _base = [hexc('#a8693f'), hexc('#bb7a49'), hexc('#9c5f38'), hexc('#b37344')][_pz % 4]
    for _px in range(-12, 12):
        c = tuple(np.clip(np.array(_base) * _tr.uniform(0.95, 1.04), 0, 255))
        _tiles.append(xform(box(c, 0.8, 0.2, 0.9), (_px * 0.8 + 0.4 + (0.4 if _pz % 2 else 0), -0.1, _pz * 0.9 + 0.45)))
TABLE = merge(*_tiles)
BLOCK = box(hexc('#8d8378'), 1.8, 0.7, 1.1)
BLOCK_TOP = 0.7

def nail_mesh():
    parts = [cylinder((0, 0, 0), 0.11, 0.26, 10) for _ in range(8)]
    parts = [xform(p, (0, 0.3 + 0.25 * k, 0)) for k, p in enumerate(parts)]          # shaft: short rings
    head = xform(cylinder((0, 0, 0), 0.3, 0.1, 12), (0, 2.28, 0))
    m = merge(*parts, head)
    return m
NAIL = nail_mesh()
_nc = NAIL.v[NAIL.f].mean(1); _nr = np.random.default_rng(3)
NAIL_THR = np.array([0.15 + 0.6 * _nr.random() * 0.6 + 0.4 * (1 - (p[1] - 0.7) / 1.7) * 0.5 for p in _nc])
SILVER = np.array([(178 + d, 186 + d, 196 + d) for d in _nr.integers(-10, 12, len(_nc))], np.float32)
NRUST = np.array([RUSTS[i] for i in _nr.integers(0, 5, len(_nc))], np.float32) * 0.92

O2 = merge(xform(icosphere(hexc('#ff5a5a'), 1, 0.11), (-0.075, 0, 0)), xform(icosphere(hexc('#ff7070'), 1, 0.11), (0.075, 0, 0)))
H2O = merge(xform(icosphere(hexc('#4fb0ff'), 1, 0.12), (0, 0, 0)),
            xform(icosphere((240, 240, 250), 1, 0.07), (-0.11, 0.08, 0)), xform(icosphere((240, 240, 250), 1, 0.07), (0.11, 0.08, 0)))
# (kind, start point, hit height, side, launch time)
MOLS = [('o', (-1.1, 2.0, 0.5), 1.8, -1, 0.15), ('w', (1.1, 1.45, 0.5), 1.35, 1, 0.35), ('o', (1.1, 2.15, -0.3), 1.85, 1, 0.9),
        ('w', (-1.1, 1.25, 0.3), 1.15, -1, 1.2), ('o', (-1.1, 1.75, -0.3), 1.55, -1, 1.9), ('w', (1.1, 1.95, 0.6), 1.7, 1, 2.3),
        ('o', (1.1, 1.15, 0.2), 1.0, 1, 2.8), ('w', (-1.1, 2.1, 0.4), 1.85, -1, 3.1)]
FLY = 0.9

def s2(t, TM):
    fr = STUDIO.copy(); motes(fr, t, 3, 26, (220, 250, 245), True, (3, 7))
    cam = Cam((0, 2.1, lerp(5.6, 5.1, ease(t / TM['dur']))), (0, 0.95, 0))
    p = clamp((t - 1.0) / (TM['dur'] - 1.4))
    k = np.clip((p - NAIL_THR) / 0.12 + 0.5, 0, 1)[:, None] * clamp((t - 0.9) / 0.4)
    nail = Mesh(NAIL.v, NAIL.f, SILVER * (1 - k) + NRUST * k)
    objs = [obj(TABLE, casts=False), obj(BLOCK, (0, 0.35, 0)), obj(nail)]
    labels = []
    for kind, st, hy, side, t0 in MOLS:
        u = (t - t0) / FLY
        if u < 0 or u > 1.25: continue
        end = np.array((side * 0.31, hy, 0.12))
        pos = np.array(st) + (end - np.array(st)) * ease(min(u, 1))
        sc = 1.0 if u < 1 else max(0.01, 1 - (u - 1) / 0.25)
        objs.append(obj(O2 if kind == 'o' else H2O, tuple(pos), (0, t * 2, t), sc * back(u / 0.3), casts=False))
        labels.append((kind, pos, u))
    render(fr, cam, objs)
    if t < 2.0:
        a = clamp(t / 0.25) * clamp((2.0 - t) / 0.25)
        for kind, pos, u in labels[:2]:
            if u > 0.85: continue
            s2d = cam.project(np.array([pos], np.float32))[0]
            img = text_layer('oxygen' if kind == 'o' else 'water', 54, (255, 150, 150) if kind == 'o' else (150, 210, 255), FB, stroke=7, scol=(10, 15, 30))
            side = -1 if s2d[0] < 540 else 1                 # label on the side away from the nail
            paste(fr, img, clamp(s2d[0] + side * 60, 140, 940), s2d[1] - 75, a)
    header(fr, ST['label']); kinetic_captions(fr, t, TM); return fr


# ---------- Mars turns from gray to red ----------
def s3(t, TM):
    fr = SPACE.copy(); stars(fr, t)
    cam = Cam((0, 0, lerp(4.6, 4.3, ease(t / TM['dur']))), (0, 0.15, 0))
    p = lerp(-0.1, 1.15, ease((t - 0.3) / (TM['dur'] - 0.8)))
    k = np.clip((p - MARS_THR) / 0.1, 0, 1)[:, None]
    cols = MARS_GRAY * (1 - k) + MARS_RED * k
    render(fr, cam, [mars_obj(1.2 + t * 0.3, (0, 0.62, 0), 1.0, cols)], ambient=0.42, diffuse=0.8, shadows=False)
    header(fr, ST['label']); kinetic_captions(fr, t, TM); return fr


# ---------- dust storm ----------
GROUND4, H4 = mground(0, 11)
_r4 = random.Random(4)
ROCKS4 = []
for i, (x, z, r) in enumerate([(-1.15, -2.6, 0.42), (1.3, -3.6, 0.36), (-0.4, -6.2, 0.6), (1.8, -7.6, 0.5)]):
    ROCKS4.append(obj(rock(RUSTS[i % 5], 300 + i, r, 1, 0.18), (x, H4(x, z) + r * 0.3, z), (0, 0, 0), (1, 0.7, 1)))
for i in range(30):
    x, z = _r4.uniform(-10, 10), _r4.uniform(-18, -2)
    if abs(x) < 2.6 and z > -8: continue
    r = _r4.uniform(0.12, 0.45)
    ROCKS4.append(obj(rock(RUSTS[i % 5], 120 + i, r, 0, 0.3), (x, H4(x, z) + r * 0.35, z)))
BUTTES4 = [obj(butte(70 + i, s), (x, -0.3, z), (0, i * 2, 0), casts=False)
           for i, (x, z, s) in enumerate([(-8, -26, 1.9), (13, -30, 1.5), (-22, -34, 2.4), (28, -40, 2.8)])]
_rw = random.Random(31)
WALL = sorted([(_rw.uniform(-14, 0), _rw.uniform(0.2, 1.0) ** 1.6 * 2.8, _rw.uniform(-11.5, -8.5), _rw.uniform(0.55, 1.15), _rw.random())
               for _ in range(110)], key=lambda q: q[2])
def dust_wall(fr, cam, t, front):
    """A billowing dust storm front rolling left -> right (soft puffs, see-through at the edges)."""
    pts = []
    for dx, y, z, r, ph in WALL:
        x = front + dx * (1 - 0.15 * (y / 2.8))          # top leans forward a bit, like a rolling front
        yy = y + 0.12 * math.sin(t * 1.3 + ph * 6)
        pts.append(((x, yy + 0.2, z), r * (1 + 0.08 * math.sin(t * 2 + ph * 9)), lerpc((128, 62, 38), (205, 128, 86), min(1, yy / 2.8)), ph))
    pts.sort(key=lambda q: -cam.project(np.array([q[0]], np.float32))[0][2])
    for p, r, c, ph in pts:
        puff(fr, cam, p, r, c, 0.85)
SKY_DUST = gradient([(0, '#a2603c'), (0.5, '#d1925f'), (1, '#e7b27f')])

def s4(t, TM):
    d = ease((t - 0.2) / 2.5)
    fr = blend(SKY_A, SKY_DUST, d)
    add_glow(fr, 800, 380, 80, (255, 240, 220), 0.45 * (1 - 0.6 * d)); cv2.circle(fr, (800, 380), 30, lerpc((255, 250, 236), (240, 205, 170), d), -1, L)
    cam = Cam((0, 1.5, lerp(4.0, 3.6, ease(t / TM['dur']))), (0, 0.6, -6))
    haze = lerpc(HAZE, (220, 160, 115), d)
    render(fr, cam, [obj(GROUND4, casts=False)] + BUTTES4 + ROCKS4, fog=(haze, 12, lerp(45, 28, d)))
    dust_wall(fr, cam, t, lerp(-2.5, 7.0, ease(t / TM['dur'] * 0.9)))
    rng = random.Random(77)
    for k in range(26):                                          # wind streaks
        y = rng.uniform(560, 1380); sp = rng.uniform(900, 1500); ln = rng.uniform(60, 160)
        x = (rng.uniform(0, 1500) + t * sp) % 1500 - 200
        ov = fr.copy(); cv2.line(ov, (int(x), int(y)), (int(x + ln), int(y)), (250, 215, 180), 3, L)
        cv2.addWeighted(ov, 0.45 * (0.3 + 0.7 * d), fr, 1 - 0.45 * (0.3 + 0.7 * d), 0, fr)
    motes(fr, t, 8, 40, (250, 205, 160), True, (2, 4))
    header(fr, ST['label']); kinetic_captions(fr, t, TM); return fr


# ---------- rover drill: gray inside ----------
GROUND5, H5 = mground(4.5, 21)
_r5 = random.Random(5)
ROCKS5 = []
for i in range(22):
    x, z = _r5.uniform(-9, 9), _r5.uniform(-14, 1.5)
    if math.hypot(x - 0.4, z) < 2.6: continue
    r = _r5.uniform(0.12, 0.4)
    ROCKS5.append(obj(rock(RUSTS[i % 5], 160 + i, r, 0, 0.3), (x, H5(x, z) + r * 0.35, z)))
BUTTES5 = [obj(butte(90 + i, s), (x, -0.3, z), (0, i, 0), casts=False)
           for i, (x, z, s) in enumerate([(-16, -26, 1.7), (6, -32, 2.3), (22, -24, 1.4)])]

BODY_C, DECK_C, DARK, GOLD = hexc('#ece6da'), hexc('#c9c3b8'), hexc('#3b3b42'), hexc('#d9a441')
WR = 0.26
def rover():
    p = [obj(box(BODY_C, 1.7, 0.5, 1.1), (0, 0.70, 0)),
         obj(box(GOLD, 1.5, 0.06, 0.96), (-0.05, 0.97, 0))]
    for zs in (1, -1):
        p.append(obj(box(DARK, 1.5, 0.08, 0.1), (0, 0.42, 0.57 * zs)))                     # rocker bar (tucks under body)
        for x in (-0.65, 0.0, 0.65):
            p.append(obj(box(DARK, 0.07, 0.22, 0.07), (x, 0.33, 0.6 * zs)))               # leg: bar -> hub
            p.append(obj(cylinder(hexc('#55555d'), WR, 0.18, 10), (x, 0.951 * WR, 0.70 * zs - 0.09), (math.pi / 2, 0, 0)))
            p.append(obj(cylinder(hexc('#9a9aa4'), 0.07, 0.19, 8), (x, 0.951 * WR, 0.70 * zs - 0.095), (math.pi / 2, 0, 0)))
    p.append(obj(cylinder(DECK_C, 0.06, 0.85, 8), (-0.55, 0.95, -0.3)))                     # mast
    p.append(obj(box(BODY_C, 0.34, 0.2, 0.24), (-0.55, 1.88, -0.3)))                        # head
    for dz in (-0.06, 0.06):
        p.append(obj(box(DARK, 0.03, 0.08, 0.07), (-0.55 + 0.175, 1.89, -0.3 + dz)))         # camera eyes
    p.append(obj(box(DECK_C, 0.18, 0.18, 0.18), (0.88, 0.80, 0.2)))                          # shoulder
    p.append(obj(box(DECK_C, 0.62, 0.09, 0.09), (1.18, 0.80, 0.2)))                          # upper arm
    p.append(obj(box(DECK_C, 0.18, 0.18, 0.18), (1.5, 0.80, 0.2)))                           # elbow
    p.append(obj(box(hexc('#8f8f98'), 0.15, 0.52, 0.15), (1.5, 0.55, 0.2)))                  # drill housing (0.29..0.81)
    return p
ROVER = rover()
DRILL = (1.5, 0.2)
SLAB_TOP = 0.14
SLAB = lathe([(0.56, -0.12), (0.52, 0.07), (0.42, SLAB_TOP)], 7, hexc('#a9492a'), 6, 0.015)   # flat-topped rock being drilled
SLAB.v[SLAB.v[:, 1] > SLAB_TOP - 0.03, 1] = SLAB_TOP
SLAB.paint(lambda p: RUSTS[int(abs(p[0] * 13 + p[2] * 7)) % 5])

def s5(t, TM):
    fr = SKY_A.copy(); add_glow(fr, 230, 400, 85, (255, 246, 225), 0.5); cv2.circle(fr, (230, 400), 32, (255, 250, 236), -1, L)
    cam = Cam((3.0, 1.9, lerp(6.6, 6.2, ease(t / TM['dur']))), (0.35, 0.5, 0))
    t2 = TM['caps'][1][1]
    dr = ease((t - (t2 + 0.2)) / 0.6)                     # bit goes down
    bot = lerp(0.31, -0.12, dr)
    bit = cylinder(hexc('#d8d8de'), 0.038, 0.35 - bot, 6)
    objs = [obj(GROUND5, casts=False)] + BUTTES5 + ROCKS5 + ROVER + [obj(SLAB, (DRILL[0], 0.0, DRILL[1]))]
    objs.append(obj(bit, (DRILL[0], bot, DRILL[1]), (0, t * 25 if dr > 0 else 0, 0)))
    g = ease((t - (t2 + 0.8)) / 1.6)
    if g > 0:
        pile = lathe([(0.05 + 0.3 * g, 0), (0.03 + 0.15 * g, 0.06 * g + 0.005), (0.001, 0.1 * g + 0.006)], 9, hexc('#8a8a8c'), 3, 0.004)
        pile.c = np.array([lerpc(hexc('#7d7d80'), hexc('#a3a3a6'), (i * 37 % 10) / 10) for i in range(len(pile.f))], np.float32)
        objs.append(obj(pile, (DRILL[0], SLAB_TOP, DRILL[1]), casts=False))
    render(fr, cam, objs, fog=(HAZE, 10, 45))
    if 0 < dr and t < t2 + 2.6:
        smoke_column(fr, cam, (DRILL[0], SLAB_TOP + 0.05, DRILL[1]), t - t2, rate=6, life=0.9, rise=0.5, grow=0.25, r0=0.05,
                     col=(170, 170, 172), alpha=0.55, drift=(0.15, 0, 0.1), seed=8)
    a1 = clamp((t - 0.6) / 0.3)
    callout(fr, cam, 'rusty red outside', (255, 214, 170), (DRILL[0] - 0.15, 0.08, DRILL[1] + 0.48), 300, 1300, a1 * (1 - clamp((t - t2 - 0.9) / 0.3)), 50)
    a2 = clamp((t - (t2 + 1.4)) / 0.3)
    callout(fr, cam, 'GRAY inside!', (225, 228, 235), (DRILL[0], SLAB_TOP + 0.03, DRILL[1] + 0.12), 300, 1300, a2, 60)
    header(fr, ST['label']); kinetic_captions(fr, t, TM); return fr


# ---------- end card ----------
STAR = star4(hexc('#ffd88a'), 1.0, 0.35)
def s6(t):
    fr = gradient([(0, '#22091c'), (1, '#5a1f33')]); stars(fr, t)
    cam = Cam((0, 0, 6), (0, 0, 0))
    render(fr, cam, [obj(STAR, (0, 1.3, 0), (0.25, t * 2.2, 0), 0.72 * bounce(t / 0.6))], ambient=0.7, diffuse=0.45, shadows=False)
    pop(fr, text_layer('Follow', 70, (255, 255, 255), FB), 540, 920, t, 0.2)
    pop(fr, text_layer('WHYZZLE', 160, (255, 214, 140), FB, stroke=8, scol=(40, 15, 30)), 540, 1060, t, 0.4)
    pop(fr, text_layer('for something new every day.', 56, (255, 220, 225), FM), 540, 1190, t, 0.7)
    return fr


def build(TM):
    return [s0, lambda t: s1(t, TM[1]), lambda t: s2(t, TM[2]), lambda t: s3(t, TM[3]),
            lambda t: s4(t, TM[4]), lambda t: s5(t, TM[5]), s6]
