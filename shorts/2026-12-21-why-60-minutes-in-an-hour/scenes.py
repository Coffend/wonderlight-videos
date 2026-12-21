import math, random, numpy as np, cv2
from lib import *
from lib3d import *

MOOD = 'upbeat'; MUSIC_VOL = 0.2
SAME_VIEW = {5}          # shot 5 continues shot 4's clock view
SFX = [(2, 1, 'pop'), (5, 1, 'pop')]
SFX_VOL = 0.45
ST = SERIES['history']
GOLD, GOLD2 = hexc('#ffc94a'), hexc('#ffe08a')
CREAM = hexc('#fff4dc')
INK = hexc('#2b2233')


# ---------- shared helpers ----------
def proj(cam, p): return cam.project(np.array([p], np.float32))[0]

def word_starts(TM, ci):
    """Start time of each word of caption chunk ci (same spread kinetic_captions uses)."""
    c, t0, dur = TM['caps'][ci]
    ws = c.replace('…', ' ').split(); wts = np.array([len(w) + 2 for w in ws], float)
    st = t0 + np.concatenate([[0], np.cumsum(wts)[:-1]]) / wts.sum() * dur
    return list(zip(ws, st))

def callout(fr, txt, col, pt, lx, ly, a, size=52, below=0):
    """below = extra px of text under the label (the leader starts under it)."""
    if a <= 0: return
    img = text_layer(txt, size, col, FB, stroke=6, scol=(10, 10, 30))
    cx = clamp(lx, img.shape[1] / 2 + 30, W - img.shape[1] / 2 - 30)
    ov = fr.copy()
    end_y = ly + (img.shape[0] / 2 - 6 + below if pt[1] > ly else -img.shape[0] / 2 + 6)
    cv2.line(ov, (int(cx), int(end_y)), (int(pt[0]), int(pt[1])), col, 6, L)
    cv2.circle(ov, (int(pt[0]), int(pt[1])), 11, col, -1, L)
    cv2.addWeighted(ov, a, fr, 1 - a, 0, fr)
    paste(fr, img, cx, ly, a)

def table(col_a, col_b, w=11.0, z0=-5.0, z1=4.0, gap='#2a1a10'):
    """Plank tabletop, top at y = 0, planks split into short segments (accurate depth)."""
    d = z1 - z0; zc = (z0 + z1) / 2
    out = [obj(box(hexc(gap), w, 0.3, d + 2.0), (0, -0.45, zc - 1.0), casts=False)]
    n = int(w / 1.1); pw = w / n; ns = max(1, int(math.ceil(d / 0.8))); sl = d / ns
    for i in range(n):
        pb = box(hexc(col_a if i % 2 else col_b), pw - 0.04, 0.3, sl + 0.002)
        for j in range(ns):
            out.append(obj(pb, (-w / 2 + pw * (i + 0.5), -0.15, z0 + sl * (j + 0.5)), casts=False))
    return out

def seg_slab(col, w, h, d, y_top, cx=0.0, cz=0.0, seg=0.8):
    """A slab built from short tiles so long faces never wedge open."""
    nx, nz = max(1, int(math.ceil(w / seg))), max(1, int(math.ceil(d / seg)))
    tile = box(col, w / nx + 0.002, h, d / nz + 0.002); out = []
    for i in range(nx):
        for j in range(nz):
            out.append(obj(tile, (cx - w / 2 + w / nx * (i + 0.5), y_top - h / 2, cz - d / 2 + d / nz * (j + 0.5)), casts=False))
    return out


# ---------- the clock (s0, s4, s5) ----------
CR = 1.2                 # body radius
CY = 1.42                # centre height above the table
FACE_Z = 0.19            # front of the dial (clock-local z)
def _zcyl(col, r, z0, z1, n=24):
    return xform(cylinder(col, r, z1 - z0, n), (0, 0, z0), (math.pi / 2, 0, 0))
def _hand(col, length, width, tail=0.14):
    return xform(box(col, width, length + tail, 0.02), (0, (length - tail) / 2, 0))
CLOCK_BODY = merge(_zcyl(hexc('#c0573a'), CR, -0.32, 0.15),
                   _zcyl(hexc('#9e432c'), CR * 0.92, -0.36, -0.32),
                   _zcyl(CREAM, 1.03, 0.15, FACE_Z))
FEET = [box(hexc('#7a3424'), 0.34, 0.42, 0.34)]
KNOB = merge(xform(cylinder(GOLD, 0.08, 0.22, 8), (0, CR - 0.05, 0)), xform(icosphere(GOLD, 1, 0.16), (0, CR + 0.24, 0)))
def _tick(big):
    return box(INK if big else hexc('#8a7b70'), 0.07 if big else 0.03, 0.17 if big else 0.07, 0.03)
TICK_BIG, TICK_SMALL = _tick(True), _tick(False)
H_HOUR = _hand(INK, 0.52, 0.09)
H_MIN = _hand(INK, 0.82, 0.065)
H_MIN_GOLD = _hand(hexc('#e09a1a'), 0.82, 0.065)
H_SEC = _hand(hexc('#e8453c'), 0.9, 0.025, 0.2)
CAP = _zcyl(GOLD, 0.075, FACE_Z, 0.31, 10)

def clock_objs(x, z, hour_a, min_a, sec_a=None, ticks60=0.0, min_gold=False, s=1.0, t=0.0):
    """Clock standing on the table (feet touch y = 0). Angles in radians, clockwise from 12."""
    c = np.array((x, CY * s, z)); out = []
    out.append(obj(CLOCK_BODY, tuple(c), (0, 0, 0), s))
    for fx in (-0.55, 0.55):     # feet: bottom at y = 0, top tucked into the round body
        out.append(obj(FEET[0], (x + fx * s, 0.21 * s, z - 0.08 * s), (0, 0, 0), s))
    out.append(obj(KNOB, tuple(c), (0, 0, 0), s))
    for k in range(12):
        a = k * math.pi / 6
        out.append(obj(TICK_BIG, tuple(c + s * np.array((0.86 * math.sin(a), 0.86 * math.cos(a), FACE_Z + 0.015))), (0, 0, -a), s, False))
    n_small = int(round(ticks60 * 60))
    for k in range(60):
        if k % 5 == 0 or k >= n_small: continue
        a = k * math.pi / 30; age = ticks60 * 60 - k
        sc = s * bounce(clamp(age / 3.0)) if ticks60 < 1 else s
        if sc <= 0.01: continue
        out.append(obj(TICK_SMALL, tuple(c + s * np.array((0.9 * math.sin(a), 0.9 * math.cos(a), FACE_Z + 0.015))), (0, 0, -a), sc, False))
    out.append(obj(H_HOUR, tuple(c + s * np.array((0, 0, 0.235))), (0, 0, -hour_a), s, False))
    out.append(obj(H_MIN_GOLD if min_gold else H_MIN, tuple(c + s * np.array((0, 0, 0.258))), (0, 0, -min_a), s, False))
    if sec_a is not None:
        out.append(obj(H_SEC, tuple(c + s * np.array((0, 0, 0.28))), (0, 0, -sec_a), s, False))
    out.append(obj(CAP, tuple(c), (0, 0, 0), s, False))
    return out

BOOKS = [obj(box(hexc(col), w, h, d), (x, h / 2 + y0, z), (0, ry, 0))
         for col, w, h, d, x, y0, z, ry in [('#3f7fbf', 0.95, 0.26, 0.75, -1.75, 0, -1.3, 0.2), ('#5aa36b', 0.9, 0.22, 0.7, -1.75, 0.26, -1.3, -0.05),
                                             ('#e0b04a', 0.8, 0.2, 0.65, -1.75, 0.48, -1.32, 0.15)]]
MUG = merge(cylinder(hexc('#ef7b5e'), 0.32, 0.62, 12), xform(cylinder(hexc('#5a3022'), 0.27, 0.01, 12), (0, 0.6, 0)))


# ---------- s0: title ----------
def s0(t):
    fr = gradient([(0, '#1f3b4d'), (1, '#4f8a8b')]); motes(fr, t, 1, 40, (255, 236, 190), True, (2, 6))
    k = ease(t / 4.0)
    cam = Cam((lerp(0.9, 0.7, k), lerp(2.6, 2.45, k), lerp(8.6, 7.9, k)), (0.1, 1.25, 0), fov=44)
    ma = t * 5.0; ha = 10 * math.pi / 6 + t * 5.0 / 12
    objs = table('#a8693c', '#b77847', 12, -4, 4.2) + clock_objs(0, 0, ha, ma) + BOOKS + [obj(MUG, (1.55, 0, -1.5))]
    render(fr, cam, objs)
    header(fr, ST['label'], clamp(t / 0.3))
    pop(fr, text_layer('Why does an hour have', 70, (255, 255, 255), FB, stroke=8, scol=(20, 30, 50), maxw=1040), 540, 1330, t, 0.3)
    pop(fr, text_layer('60 MINUTES?', 150, GOLD2, FB, stroke=12, scol=(90, 50, 10), maxw=1060), 540, 1505, t, 0.8, 0.45)
    return fr


# ---------- s1: ancient Mesopotamia ----------
SAND, SAND2 = hexc('#e9c98a'), hexc('#d9b06c')
def _ground_h(x, z):
    d = z + 9 + 0.8 * math.sin(x / 4)
    return -0.35 if abs(d) < 1.2 else (0.0 if abs(d) > 1.6 else -0.35 * (1.6 - abs(d)) / 0.4)
GROUND = grid(46, 40, 70, 44, _ground_h, lambda p: hexc('#7fc46a') if -0.3 < p[1] < -0.02 else (SAND if (int(p[0] * 0.7) + int(p[2] * 0.7)) % 2 else SAND2), seed=5)
def river(t):
    return grid(46, 6, 70, 5, lambda x, z: -0.18 + 0.03 * math.sin(x * 0.8 + t * 2), lambda p: hexc('#3aa6c9'), seed=6)

def ziggurat():
    cols = ['#c98f55', '#b97f48', '#d49c62', '#a86f3d']
    tiers = [(6.0, 0.9), (4.4, 0.8), (3.0, 0.7), (1.5, 0.65)]
    out, y = [], 0.0
    for i, (w, h) in enumerate(tiers):
        out.append(xform(box(hexc(cols[i]), w, h, w), (0, y + h / 2, 0))); y += h
    # front stairs: ground -> tier 1 -> tier 2, each touching the face it climbs
    def stair(z0, y0, z1, y1):
        ln = math.hypot(z0 - z1, y1 - y0); ang = math.atan2(y1 - y0, z0 - z1)
        return xform(box(hexc('#e2b277'), 0.9, 0.12, ln), ((z0 + z1) / 2 * 0 + 0, (y0 + y1) / 2 - 0.06, (z0 + z1) / 2), (ang, 0, 0))
    out.append(stair(4.7, 0.0, 3.0, 0.9))
    out.append(stair(2.95, 0.9, 2.2, 1.7))
    out.append(stair(2.18, 1.7, 1.5, 2.4))
    return merge(*out)
ZIG = ziggurat()

def house(seed):
    rng = random.Random(seed); w, h, d = rng.uniform(0.9, 1.4), rng.uniform(0.6, 0.9), rng.uniform(0.9, 1.3)
    body = box(hexc(rng.choice(['#dcb37a', '#cfa46b', '#e4c08a'])), w, h, d)
    door = box(hexc('#6b4426'), 0.22, 0.38, 0.02)
    return merge(xform(body, (0, h / 2, 0)), xform(door, (0, 0.19, d / 2 + 0.01)))
HOUSES = [obj(house(i), (x, 0, z), (0, ry, 0)) for i, (x, z, ry) in enumerate([(-5.2, 1.6, 0.3), (-6.6, -0.8, -0.2), (5.4, 2.0, -0.3), (6.8, -0.6, 0.25), (-4.6, 4.2, 0.1), (5.0, 4.6, -0.1)])]
MPALMS = [obj(palm(i, 1.1), (x, 0, z), (0, i * 1.7, 0)) for i, (x, z) in enumerate([(-3.8, -5.5), (-1.0, -6.3), (2.6, -5.8), (4.6, -6.6), (-7.5, 3.0), (7.8, 2.6), (-8.8, -4.0), (8.6, -4.4)])]
MHILLS = [obj(far_island(60 + i, s, '#d7b47e'), (x, -0.2, z), (0, i, 0), (1, 0.45, 1), casts=False) for i, (x, z, s) in enumerate([(-16, -22, 1.6), (10, -26, 2.0), (24, -16, 1.2), (-27, -12, 1.3)])]
MCLOUDS = [(cloud(70 + i, s), x, y, z) for i, (x, y, z, s) in enumerate([(-9, 5.2, -22, 1.4), (10, 6.0, -26, 1.8), (-20, 6.5, -28, 1.6)])]

def s1(t, TM):
    fr = sun_sky('#f2a65a', '#f7d39a', '#fff1d6', sun=(800, 380))
    k = ease(t / TM['dur'])
    tgt = (0, 1.4, 0)
    cam = Cam(orbit(tgt, lerp(16.5, 14.5, k), 22, 15), tgt, fov=50)
    cl = [obj(c, (x + t * 0.3, y, z), casts=False) for c, x, y, z in MCLOUDS]
    render(fr, cam, [obj(GROUND, casts=False), obj(river(t), (0, 0, -9), casts=False), obj(ZIG)] + HOUSES + MPALMS + MHILLS + cl,
           fog=((255, 236, 205), 16, 60))
    birds_2d(fr, t, 5, 4, 470, (90, 60, 40))
    a = clamp((t - TM['caps'][1][1]) / 0.3)
    callout(fr, 'Sumer & Babylon', (255, 245, 225), proj(cam, (0, 2.75, 0)), 540, 560, a, 56)
    header(fr, ST['label']); kinetic_captions(fr, t, TM); return fr


# ---------- s2: 60 clay tokens on a tablet split into equal groups ----------
NCOL, NROW = 12, 5
PAL = [hexc(c) for c in ['#ff7a59', '#4fb0ff', '#ffc94a', '#7bd36a', '#c58cff', '#ff8fb1']]
CLAY = hexc('#caa27a')
TOKEN = lathe([(0.17, 0), (0.18, 0.08), (0.13, 0.2), (0.001, 0.24)], 8, (255, 255, 255))
SPLITS = [('halves', 2, lambda i, j: i // 6, 'col'), ('thirds', 3, lambda i, j: i // 4, 'col'), ('quarters', 4, lambda i, j: i // 3, 'col'),
          ('fifths', 5, lambda i, j: j, 'row'), ('sixths', 6, lambda i, j: i // 2, 'col')]
SP_X, SP_Z, GAP = 0.32, 0.38, 0.19

def layout(split):
    """Token positions + colors for a split (None = no split)."""
    pos, col = [], []
    for j in range(NROW):
        for i in range(NCOL):
            x = (i - (NCOL - 1) / 2) * SP_X; z = (j - (NROW - 1) / 2) * SP_Z; c = CLAY
            if split is not None:
                _, n, g, kind = SPLITS[split]; gi = g(i, j)
                if kind == 'col': x += (gi - (n - 1) / 2) * GAP
                else: z += (gi - (n - 1) / 2) * GAP * 0.6
                c = PAL[gi]
            pos.append((x, z)); col.append(c)
    return pos, col

def s2(t, TM):
    fr = gradient([(0, '#3a2414'), (1, '#7a4a28')]); motes(fr, t, 2, 35, (255, 220, 160), True, (2, 5))
    cam = Cam((0, 8.5, 7.7), (0, -0.5, 0.4), fov=50)
    ws = word_starts(TM, 1)[:5]
    cur, since = None, 0.0
    for si, (_, st) in enumerate(ws):
        if t >= st: cur, since = si, t - st
    P0, C0 = layout(cur - 1 if cur else None) if cur is not None else layout(None)
    P1, C1 = layout(cur)
    m = ease(since / 0.35) if cur is not None else 1.0
    objs = table('#8a5530', '#97603a', 14, -3.6, 7.0)
    objs += seg_slab(hexc('#b98a5e'), 6.6, 0.22, 3.1, 0.22)                # clay tablet
    t_in = 0.0
    for n in range(NCOL * NROW):
        x = lerp(P0[n][0], P1[n][0], m); z = lerp(P0[n][1], P1[n][1], m)
        c = tuple(lerp(C0[n][q], C1[n][q], m) for q in range(3))
        tok = Mesh(TOKEN.v, TOKEN.f, c)
        sc = bounce(clamp((t - t_in - n * 0.022) / 0.5))
        if sc > 0.01: objs.append(obj(tok, (x, 0.22, z), (0, n * 0.7, 0), sc * 0.9))
    render(fr, cam, objs)
    # big counter above the tablet
    if cur is None:
        pop(fr, text_layer('60', 190, GOLD2, FB, stroke=12, scol=(70, 35, 10)), 540, 430, t, 0.05)
    else:
        n = SPLITS[cur][1]
        lbl = text_layer(f'60 ÷ {n} = {60 // n}', 120, (255, 255, 255), FB, stroke=10, scol=(50, 25, 10))
        paste(fr, lbl, 540, 430, 1.0, lerp(1.15, 1.0, ease(since / 0.2)))
        no_t = [st for w, st in word_starts(TM, 1) if w.lower().startswith('no')][0]
        word = text_layer('NO LEFTOVERS!' if t >= no_t else SPLITS[cur][0].upper(), 64, (255, 255, 255) if t >= no_t else PAL[cur], FB, stroke=7, scol=(30, 15, 5))
        paste(fr, word, 540, 560, 1.0)
    header(fr, ST['label']); kinetic_captions(fr, t, TM); return fr


# ---------- s3: Egyptian sundial plaza, 12 day + 12 night hours ----------
def sector(col, r0, r1, a0, a1, h, n=3):
    v = []
    for y in (0, h):
        for r in (r0, r1):
            for q in range(n + 1):
                a = lerp(a0, a1, q / n); v.append((r * math.cos(a), y, r * math.sin(a)))
    idx = lambda y, r, q: y * 2 * (n + 1) + r * (n + 1) + q
    f = []
    for q in range(n):
        for y in (0, 1):
            f += [(idx(y, 0, q), idx(y, 1, q), idx(y, 1, q + 1)), (idx(y, 0, q), idx(y, 1, q + 1), idx(y, 0, q + 1))]
        for r in (0, 1):
            f += [(idx(0, r, q), idx(1, r, q), idx(1, r, q + 1)), (idx(0, r, q), idx(1, r, q + 1), idx(0, r, q + 1))]
    for q in (0, n):
        f += [(idx(0, 0, q), idx(0, 1, q), idx(1, 1, q)), (idx(0, 0, q), idx(1, 1, q), idx(1, 0, q))]
    return Mesh(v, f, col).orient()

DIAL_BASE = merge(cylinder(hexc('#cdb48a'), 3.0, 0.12, 32), xform(cylinder(hexc('#e3cfa6'), 2.85, 0.06, 32), (0, 0.12, 0)))
DIAL_TOP = 0.18
STONE = hexc('#d9c6a0')
SECT = []                                         # 24 wedges; 0..11 = back half (day), 12..23 = front half (night)
for k in range(24):
    a0 = math.pi + k * math.pi / 12 + 0.02; a1 = a0 + math.pi / 12 - 0.04
    SECT.append(sector(STONE, 0.75, 2.7, a0, a1, 0.05))
OBELISK = merge(lathe([(0.32, 0), (0.22, 2.4)], 4, hexc('#e8d3a4')), xform(lathe([(0.22, 0), (0.001, 0.32)], 4, GOLD), (0, 2.4, 0)),
                xform(box(hexc('#bfa37a'), 0.9, 0.18, 0.9), (0, 0.09, 0)))
PYR = [obj(xform(lathe([(1.0, 0), (0.001, 1.0)], 4, hexc('#e6c27e'), cap_top=False), rot=(0, math.pi / 4, 0), scale=(s, s * 0.95, s)), (x, -0.05, z), casts=False)
       for x, z, s in [(-2.9, -7.6, 1.3), (3.1, -8.0, 1.6)]]
EPALMS = [obj(palm(20 + i, 1.0), (x, 0, z), (0, i * 2.1, 0)) for i, (x, z) in enumerate([(-5.6, -5.4), (5.8, -5.6)])]
EBUSH = [obj(bush(30 + i, 0.9), (x, 0, z)) for i, (x, z) in enumerate([(-4.2, 2.6), (4.3, 2.4)])]
def _eg_h(x, z):
    d = z + 11 + 0.6 * math.sin(x / 5)
    return -0.35 if abs(d) < 1.4 else (0.0 if abs(d) > 1.8 else -0.35 * (1.8 - abs(d)) / 0.4)
EGROUND = grid(46, 40, 70, 44, _eg_h, lambda p: hexc('#7fc46a') if -0.3 < p[1] < -0.02 else (hexc('#f0d397') if (int(p[0] * 0.6) + int(p[2] * 0.6)) % 2 else hexc('#e6c584')), seed=8)
DAYC, NIGHTC = hexc('#ffc23a'), hexc('#2d3f8c')

def s3(t, TM):
    fr = sun_sky('#58b8f0', '#b5e1f7', '#fdf4dc', sun=(860, 330))
    tgt = (0, -0.5, -0.3)
    cam = Cam(orbit(tgt, 12.6, 0, 33), tgt, fov=50)
    d0, d1 = 0.5, TM['caps'][0][1] + TM['caps'][0][2]          # day wedges light up during chunk 1
    n0 = TM['caps'][1][1]; n1 = n0 + TM['caps'][1][2] - 0.1   # night wedges during chunk 2
    objs = [obj(EGROUND, casts=False), obj(river(t), (0, 0, -11), casts=False), obj(DIAL_BASE), obj(OBELISK, (0, DIAL_TOP, 0))] + PYR + EBUSH
    for k in range(24):
        if k < 12: p = clamp((t - d0 - k * (d1 - d0) / 12) / 0.2)
        else: p = clamp((t - n0 - (k - 12) * (n1 - n0) / 12) / 0.15)
        tgtc = DAYC if k < 12 else NIGHTC
        c = tuple(lerp(STONE[q], tgtc[q], p) for q in range(3))
        m = Mesh(SECT[k].v, SECT[k].f, c); m.e[:] = p > 0.5 and k < 12
        objs.append(obj(m, (0, DIAL_TOP - 0.02, 0), (0, 0, 0), 1.0, False))
    render(fr, cam, objs, fog=((250, 240, 220), 16, 60))
    birds_2d(fr, t, 8, 3, 470)
    callout(fr, '12 day hours', (255, 214, 90), proj(cam, (-1.6, DIAL_TOP + 0.05, -1.3)), 300, 560, clamp((t - 1.2) / 0.3), 54)
    callout(fr, '12 night hours', (190, 205, 255), proj(cam, (1.4, DIAL_TOP + 0.05, 1.2)), 820, 640, clamp((t - n0 - 0.2) / 0.3), 54)
    header(fr, ST['label']); kinetic_captions(fr, t, TM); return fr


# ---------- s4 / s5: close on the clock, 60 minute ticks, Latin names ----------
TEL_JOINT = np.array((1.95, 1.45, -1.3))
def telescope():
    out = []
    for a in (0.3, 2.4, 4.4):                    # tripod legs from the table up into the joint
        foot = np.array((TEL_JOINT[0] + 0.55 * math.cos(a), 0.0, TEL_JOINT[2] + 0.55 * math.sin(a)))
        d = TEL_JOINT + np.array((0, 0.05, 0)) - foot; ln = float(np.linalg.norm(d)); u = d / ln
        rz = -math.asin(clamp(u[0], -1, 1)); rx = math.atan2(u[2], u[1])
        out.append(obj(cylinder(hexc('#6b4a2b'), 0.035, ln, 6), tuple(foot), (rx, 0, rz)))
    tube = merge(cylinder(hexc('#2f5fa8'), 0.13, 1.5, 12), xform(cylinder(GOLD, 0.15, 0.12, 12), (0, 1.42, 0)),
                 xform(cylinder(hexc('#21457d'), 0.07, 0.35, 10), (0, -0.33, 0)))
    dr = np.array((math.sin(0.42), math.cos(0.42), 0))
    out.append(obj(tube, tuple(TEL_JOINT + np.array((0, 0.12, 0)) - 0.72 * dr), (0, 0, -0.42)))
    out.append(obj(box(hexc('#3a2a1c'), 0.22, 0.16, 0.22), tuple(TEL_JOINT + np.array((0, 0.02, 0)))))
    return out
TEL = telescope()
SCROLL = merge(xform(cylinder(hexc('#f3e2b8'), 0.16, 1.3, 10), (0, 0, 0), (0, 0, math.pi / 2)))
CAM45 = Cam((0.3, 2.4, 9.0), (0.3, 1.05, 0), fov=44)
MIN_A0 = 2 * math.pi * 10 / 60; HOUR_A0 = 2 * math.pi * (10 + 10 / 60) / 12

def desk(fr, t, mood_sky=True):
    fr[:] = gradient([(0, '#0d1433'), (1, '#2a2f66')]); motes(fr, t, 4, 55, (255, 240, 200), False, (1, 4))

def desk_objs():
    return table('#8a5530', '#97603a', 12, -3.4, 6.8) + TEL + [obj(SCROLL, (-1.9, 0.16, 0.6), (0, 0.4, 0))]

def s4(t, TM):
    fr = np.zeros((H, W, 3), np.uint8); desk(fr, t)
    c2 = TM['caps'][1][1]; tk = clamp((t - c2) / (TM['caps'][1][2] * 0.9))
    render(fr, CAM45, desk_objs() + clock_objs(0, 0, HOUR_A0, MIN_A0, None, tk if t > c2 else 0.0))
    if t > c2:
        n = int(round(tk * 60))
        paste(fr, text_layer(f'{max(1, n)}', 120, GOLD2, FB, stroke=10, scol=(40, 25, 10)), 540, 290, 1.0)
        paste(fr, text_layer('parts in 1 hour', 54, (230, 230, 255), FB, stroke=6, scol=(10, 10, 30)), 540, 390, clamp((t - c2) / 0.3))
    header(fr, ST['label']); kinetic_captions(fr, t, TM); return fr

def s5(t, TM):
    fr = np.zeros((H, W, 3), np.uint8); desk(fr, t)
    c1, c2 = TM['caps'][0][1], TM['caps'][1][1]
    # minute hand turns gold while it is named, then the second hand appears and ticks
    gold = 0.4 < t
    sec = None
    if t > c2 + 0.1:
        ticks = int((t - c2 - 0.1) / 0.5); frac = (t - c2 - 0.1) / 0.5 - ticks
        sec = 2 * math.pi * (40 + ticks + ease(clamp(frac / 0.18))) / 60   # starts at :40, well clear of the minute hand
    render(fr, CAM45, desk_objs() + clock_objs(0, 0, HOUR_A0, MIN_A0, sec, 1.0, gold))
    cc = np.array((0, CY, 0))
    mtip = cc + 0.6 * np.array((math.sin(MIN_A0), math.cos(MIN_A0), 0)) + np.array((0, 0, 0.27))
    callout(fr, 'pars minuta prima', (255, 200, 110), proj(CAM45, mtip), 800, 250, clamp((t - 0.4) / 0.3), 44, 85)
    paste(fr, text_layer('= MINUTE', 64, GOLD2, FB, stroke=7, scol=(40, 25, 10)), 800, 322, clamp((t - 1.2) / 0.3))
    if sec is not None:
        stip = cc + 0.62 * np.array((math.sin(sec), math.cos(sec), 0)) + np.array((0, 0, 0.29))
        a = clamp((t - c2 - 0.1) / 0.3)
        callout(fr, 'pars minuta secunda', (255, 140, 130), proj(CAM45, stip), 265, 250, a, 44, 85)
        paste(fr, text_layer('= SECOND', 64, (255, 160, 150), FB, stroke=7, scol=(40, 10, 10)), 265, 322, clamp((t - c2 - 1.4) / 0.3))
    header(fr, ST['label']); kinetic_captions(fr, t, TM); return fr


# ---------- s6: end card ----------
STAR = star4(hexc('#ffd88a'), 1.0, 0.35)
def s6(t):
    fr = gradient([(0, '#2a160c'), (1, '#6a3d1f')]); motes(fr, t, 6, 50, (255, 220, 150), True, (2, 6))
    cam = Cam((0, 0, 6), (0, 0, 0))
    render(fr, cam, [obj(STAR, (0, 1.05, 0), (0.25, t * 2.2, 0), 0.85 * bounce(t / 0.6))], ambient=0.7, diffuse=0.45, shadows=False)
    pop(fr, text_layer('Follow', 70, (255, 255, 255), FB), 540, 920, t, 0.2)
    pop(fr, text_layer('WHYZZLE', 160, (255, 214, 140), FB, stroke=8, scol=(30, 20, 60)), 540, 1060, t, 0.4)
    pop(fr, text_layer('for something new every day.', 56, (255, 230, 200), FM), 540, 1190, t, 0.7)
    return fr


def build(TM):
    return [s0, lambda t: s1(t, TM[1]), lambda t: s2(t, TM[2]), lambda t: s3(t, TM[3]),
            lambda t: s4(t, TM[4]), lambda t: s5(t, TM[5]), s6]
