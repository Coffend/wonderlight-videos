import math, random, numpy as np, cv2
from lib import *
from lib3d import *
from lib3d import _rot

MOOD = 'upbeat'; MUSIC_VOL = 0.2
SAME_VIEW = set()
SFX = [(4, 1, 'whoosh')]
SFX_VOL = 0.5
ST = SERIES['how-it-works']

# ---------- the hot air balloon (basket bottom at y = 0) ----------
MOUTH, MR = 1.35, 0.42             # envelope mouth height + radius
BK = 0.31                          # basket half-width
ENV_PROF = [(MR, 0), (0.75, 0.45), (1.2, 1.05), (1.5, 1.75), (1.58, 2.35), (1.45, 2.95), (1.05, 3.45), (0.55, 3.74)]
TOP_Y = MOUTH + ENV_PROF[-1][1]

def rod(p0, p1, r, col, n=5):
    """Thin prism from p0 to p1 (ropes, struts): ends sit exactly on the two points."""
    p0, p1 = np.array(p0, float), np.array(p1, float); d = p1 - p0; d /= np.linalg.norm(d)
    a = np.cross(d, [1, 0, 0] if abs(d[0]) < 0.9 else [0, 1, 0]); a /= np.linalg.norm(a); b = np.cross(d, a)
    v = [p + r * (math.cos(2 * math.pi * i / n) * a + math.sin(2 * math.pi * i / n) * b) for p in (p0, p1) for i in range(n)]
    f = []
    for i in range(n):
        j = (i + 1) % n; f += [(i, j, n + j), (i, n + j, n + i)]
    v += [p0, p1]; f += [(2 * n, j, i) for i, j in [(i, (i + 1) % n) for i in range(n)]] + [(2 * n + 1, n + i, n + (i + 1) % n) for i in range(n)]
    m = Mesh(v, f, col)
    cen = (p0 + p1) / 2
    for k, (x, y, z) in enumerate(m.f):                  # wind outward from the rod axis
        tri = m.v[[x, y, z]]; nrm = np.cross(tri[1] - tri[0], tri[2] - tri[0]); c = tri.mean(0) - cen
        c = c - np.dot(c, d) * d if np.linalg.norm(c - np.dot(c, d) * d) > 1e-4 else c
        if np.dot(nrm, c) < 0: m.f[k] = (x, z, y)
    return m

def balloon(c1, c2, band='#ffd34d'):
    c1, c2, band = hexc(c1), hexc(c2), hexc(band)
    env = lathe([(r, MOUTH + y) for r, y in ENV_PROF], 16, c1)
    def col(p):
        y = p[1] - MOUTH
        if y < 0.02: return hexc('#4a2418')                 # dark open mouth
        if y > 3.7: return hexc('#f4efe6')                  # top vent cap
        if 1.65 < y < 1.95: return band
        g = int(((math.atan2(p[2], p[0]) + math.pi) / (2 * math.pi)) * 16) % 16
        return c1 if g % 2 else c2
    env.paint(col)
    wick, rim = hexc('#b07a3c'), hexc('#7d5226')
    basket = merge(xform(box(wick, 2 * BK, 0.5, 2 * BK), (0, 0.25, 0)), xform(box(rim, 2 * BK + 0.06, 0.07, 2 * BK + 0.06), (0, 0.52, 0)))
    ropes, rc = [], hexc('#3b2f2a')
    top_pts = []
    for sx, sz in [(1, 1), (-1, 1), (-1, -1), (1, -1)]:
        a = math.atan2(sz, sx); top = (MR * 0.97 * math.cos(a), MOUTH + 0.02, MR * 0.97 * math.sin(a)); top_pts.append(top)
        ropes.append(rod((sx * (BK - 0.02), 0.55, sz * (BK - 0.02)), top, 0.018, rc))
    burner = xform(cylinder(hexc('#9aa3ad'), 0.13, 0.15, 10), (0, 0.9, 0))
    struts = []
    for (sx, sz), tp in zip([(1, 1), (-1, 1), (-1, -1), (1, -1)], top_pts):
        lo = np.array((sx * (BK - 0.02), 0.55, sz * (BK - 0.02))); k = (0.97 - 0.55) / (MOUTH + 0.02 - 0.55)
        at = lo + (np.array(tp) - lo) * k                    # the point on the rope at burner height
        struts.append(rod((0, 0.97, 0), tuple(at), 0.015, hexc('#6d757e')))
    return merge(env, basket, burner, *ropes, *struts)

MAIN = balloon('#ff4f5e', '#ffffff')
BG_BALLOONS = [balloon('#3c8dff', '#ffd34d', '#ffffff'), balloon('#22c08a', '#ff9f3d', '#ffffff'), balloon('#9a5cff', '#ff7eb6', '#ffd34d')]

def flame(t, power):
    """Burner flame shooting from the burner top into the mouth. power 0..1."""
    if power <= 0.02: return []
    h = (0.14 + 0.32 * power) * (1 + 0.12 * math.sin(t * 31) + 0.06 * math.sin(t * 53))
    out = []
    for r, hh, c in [(0.11, h, hexc('#ff7a1a')), (0.06, h * 1.25, hexc('#ffe066'))]:
        m = cone(c, r, hh, 7); m.e[:] = True; out.append((m, 1.05))
    return out

def balloon_objs(pos, t=0.0, power=0.0, which=None, rot=0.0, scale=1.0, casts=True):
    m = MAIN if which is None else which
    objs = [obj(m, pos, (0, rot, 0), scale, casts)]
    for fm, y in flame(t, power):
        objs.append(obj(fm, (pos[0], pos[1] + y * scale, pos[2]), (0, 0, 0), scale, casts=False))
    return objs

# ---------- countryside ----------
def hfn(x, z):
    r = math.hypot(x, z); w = clamp((r - 9) / 10)
    return w * (0.9 * math.sin(x * 0.17) + 0.7 * math.cos(z * 0.21 + 1) + 0.6)
FIELD_COLS = ['#7fcf5c', '#a6d95a', '#e8d27a', '#5fbf5a', '#c9df6a', '#8ccf6c', '#e0b85c']
def fcol(p):
    i = int(math.floor((p[0] + 200) / 7.5)); j = int(math.floor((p[2] + 200) / 6.0))
    return hexc(FIELD_COLS[(i * 7 + j * 3 + (i * j) % 5) % len(FIELD_COLS)])
FIELD = grid(60, 60, 130, 130, hfn, fcol, seed=5)
rng0 = random.Random(8); TREES = []
while len(TREES) < 46:
    x, z = rng0.uniform(-40, 40), rng0.uniform(-55, 8)
    if abs(x) < 11 and z > -16: continue
    if -14 < x < 6 and z > -40: continue
    TREES.append(obj(tree(len(TREES), rng0.uniform(0.9, 1.4)), (x, hfn(x, z) - 0.05, z), (0, rng0.uniform(0, 6), 0), casts=False))
NEAR_BUSHES = [obj(bush(i, 1.0), (x, 0.0, z)) for i, (x, z) in enumerate([(-2.6, 0.6), (3.4, -1.6), (-3.4, -2.2)])]
HILLS_FAR = [obj(far_island(60 + i, s, c), (x, -0.3, z), (0, i, 0), casts=False)
             for i, (x, z, s, c) in enumerate([(-38, -62, 4.2, '#7aa9a0'), (-8, -66, 3.4, '#86b3a6'), (22, -64, 4.6, '#7aa9a0'), (48, -56, 3.0, '#8fbcae')])]
CLOUDS = [(cloud(90 + i, s), x, y, z) for i, (x, y, z, s) in enumerate([(-14, 15, -40, 2.6), (12, 18, -45, 3.0), (26, 13, -34, 2.0), (-30, 19, -50, 3.2), (2, 22, -55, 3.4)])]

def countryside(fr, cam, t, extra=(), sky=None, fog=(232, 244, 252)):
    fr[:] = sky if sky is not None else sun_sky(sun=(250, 380))
    cl = [obj(c, (x + t * 0.3, y, z), casts=False) for c, x, y, z in CLOUDS]
    render(fr, cam, [obj(FIELD, casts=False)] + TREES + HILLS_FAR + cl + list(extra), fog=(fog, 25, 90))

def bg_balloons(t, sets):
    out = []
    for k, (x, y, z, s, r) in enumerate(sets):
        out += [obj(BG_BALLOONS[k % 3], (x, y + 0.15 * math.sin(t * 0.9 + k), z), (0, r, 0), s, casts=False)]
    return out

def s0(t):
    fr = np.zeros((H, W, 3), np.uint8)
    cam = Cam(orbit((0, 4.0, 0), lerp(14, 12.8, ease(t / 4.3)), 18, 7), (0, 4.0, 0))
    by = 3.0 + 0.12 * math.sin(t * 1.3)
    extra = balloon_objs((0, by, 0), t, 0.5 + 0.3 * math.sin(t * 2), rot=t * 0.15, casts=False) + \
        bg_balloons(t, [(-15, 5, -14, 0.8, 0.3), (14, 8.5, -26, 0.9, 1.2), (-26, 11, -42, 1.0, 2.0)])
    countryside(fr, cam, t, extra)
    header(fr, ST['label'], clamp(t / 0.3))
    pop(fr, text_layer('How do hot air balloons', 70, (255, 255, 255), FB, stroke=8, scol=(20, 30, 60), maxw=1040), 540, 1330, t, 0.3)
    pop(fr, text_layer('FLY?', 180, (255, 214, 80), FB, stroke=12, scol=(120, 30, 40)), 540, 1520, t, 0.8, 0.45)
    return fr

def s1(t, TM):
    fr = np.zeros((H, W, 3), np.uint8)
    t2 = TM['caps'][1][1]
    power = 0.25 + 0.75 * ease((t - t2) / 0.25) if t > t2 else 0.25
    eye = np.array((2.5, 1.5, 4.7)); tgt = np.array((0, 0.95, 0))
    eye = tgt + (eye - tgt) * lerp(1.0, 0.92, ease(t / TM['dur']))      # slow push straight in
    cam = Cam(eye, tgt, fov=52)
    extra = balloon_objs((0, 0, 0), t, power, rot=0.4)
    countryside(fr, cam, t, extra + NEAR_BUSHES + bg_balloons(t, [(-12, 7, -20, 0.9, 0.5), (9, 10, -30, 1.0, 1.8)]))
    if power > 0.3:
        glow_at(fr, cam, (0, 1.25, 0), 60, (255, 150, 50), 0.35 + 0.4 * power * (0.85 + 0.15 * math.sin(t * 23)))
        glow_at(fr, cam, (0, 1.6, 0), 120, (255, 120, 40), 0.25 * power)
    header(fr, ST['label']); kinetic_captions(fr, t, TM); return fr

# ---------- glass boxes of air molecules ----------
FACES = [((0, 1, 2, 3), (0, 0, -1)), ((4, 5, 6, 7), (0, 0, 1)), ((0, 1, 5, 4), (0, -1, 0)), ((3, 2, 6, 7), (0, 1, 0)),
         ((0, 3, 7, 4), (-1, 0, 0)), ((1, 2, 6, 5), (1, 0, 0))]
def box_corners(hw, hh):
    return np.array([(-hw, -hh, -hw), (hw, -hh, -hw), (hw, hh, -hw), (-hw, hh, -hw), (-hw, -hh, hw), (hw, -hh, hw), (hw, hh, hw), (-hw, hh, hw)], float)

def glass(fr, cam, corners, normals, open_top, front, col=(255, 255, 255)):
    """Draw a glass box's edges: front=False → edges of back faces only; True → front edges + faint glass fill."""
    pr = cam.project(np.asarray(corners, np.float32))[:, :2]
    ov = fr.copy(); drew = False
    for k, (idx, _) in enumerate(FACES):
        if open_top and k == 3: continue
        c = np.asarray(corners)[list(idx)].mean(0)
        facing = np.dot(normals[k], cam.e - c) > 0
        if facing != front: continue
        pts = np.round(pr[list(idx)]).astype(np.int32)
        if front: cv2.fillPoly(ov, [pts], col, L)
        cv2.polylines(fr if not front else ov, [pts], True, col, 5, L); drew = True
    if front and drew: cv2.addWeighted(ov, 0.22, fr, 0.78, 0, fr)
    if front:
        for k, (idx, _) in enumerate(FACES):
            if open_top and k == 3: continue
            c = np.asarray(corners)[list(idx)].mean(0)
            if np.dot(normals[k], cam.e - c) > 0:
                cv2.polylines(fr, [np.round(pr[list(idx)]).astype(np.int32)], True, col, 5, L)

def tri(x): x = x % 2.0; return x if x < 1 else 2 - x

BOX_HW, BOX_HH, BR = 0.72, 0.72, 0.1
COOL_C, HOT_C = hexc('#4fa8ff'), hexc('#ff6a3d')
TABLE = box(hexc('#f2c59a'), 16, 0.3, 14)
TABLE3 = box(hexc('#e9d3ff'), 18, 0.3, 16)
PLATE = merge(cylinder(hexc('#3b3b46'), 0.9, 0.12, 16), xform(cylinder(hexc('#ff4a2a'), 0.7, 0.02, 16), (0, 0.12, 0)))
PLATE_TOP = 0.14
COASTER = cylinder(hexc('#8a8fa0'), 0.9, PLATE_TOP, 16)
STUDIO = gradient([(0, '#ffb36b'), (0.6, '#ffd9b0'), (1, '#fff0dc')])

def molecules(seed, n, dist, centre, hw, hh, col, escape=None, t=0.0, casts=True):
    rng = random.Random(seed); out = []
    for i in range(n):
        ph = [rng.random() * 2 for _ in range(3)]; sp = [rng.uniform(0.7, 1.3) for _ in range(3)]
        lo, hi = -hw + BR * 1.5, hw - BR * 1.5; ylo, yhi = -hh + BR * 1.5, hh - BR * 1.5
        p = [lo + tri(ph[0] + dist * sp[0] / (hi - lo)) * (hi - lo), ylo + tri(ph[1] + dist * sp[1] / (yhi - ylo)) * (yhi - ylo),
             lo + tri(ph[2] + dist * sp[2] / (hi - lo)) * (hi - lo)]
        s = 1.0
        if escape and i < len(escape):
            te, dte = escape[i]
            if t > te:
                d = t - te; p[1] = p[1] + d * 3.0
                if p[1] > hh: p[0] += 0.9 * (p[1] - hh)
                s = clamp(1 - (p[1] - (hh + 1.0)) / 0.8)
                if s <= 0: continue
        m = icosphere(col, 1, BR)
        out.append(obj(m, (centre[0] + p[0], centre[1] + p[1], centre[2] + p[2]), (0, 0, 0), s, casts))
    return out

def label(fr, cam, txt, at, col, a, dy=95):
    if a <= 0: return
    pt = cam.project(np.array([at], np.float32))[0]
    img = text_layer(txt, 58, col, FB, stroke=7, scol=(30, 20, 40))
    ov = fr.copy(); cv2.line(ov, (int(pt[0]), int(pt[1] - dy + 34)), (int(pt[0]), int(pt[1]) - 6), col, 5, L)
    cv2.circle(ov, (int(pt[0]), int(pt[1])), 8, col, -1, L); cv2.addWeighted(ov, a, fr, 1 - a, 0, fr)
    paste(fr, img, clamp(pt[0], img.shape[1] / 2 + 24, W - img.shape[1] / 2 - 24), pt[1] - dy, a)

def speed_dist(t, v0, v1, t0, ramp):
    ts = np.linspace(0, max(t, 1e-3), 120); v = v0 + (v1 - v0) * np.clip((ts - t0) / ramp, 0, 1) ** 1.5
    return float(np.trapezoid(v, ts)) if hasattr(np, 'trapezoid') else float(np.trapz(v, ts))

def s2(t, TM):
    fr = STUDIO.copy(); motes(fr, t, 7, 26, (255, 245, 230), True, (3, 7))
    tgt = np.array((0, 1.0, 0)); eye = np.array((0, 3.5, 8.9))
    eye = tgt + (eye - tgt) * lerp(1.0, 0.95, ease(t / TM['dur']))
    cam = Cam(eye, tgt, fov=50)
    cl_c = (-1.0, PLATE_TOP + BOX_HH, 0); hot_c = (1.0, PLATE_TOP + BOX_HH, 0)
    heat = ease((t - 0.3) / 1.6)
    te = TM['caps'][1][1]
    cool = molecules(1, 16, 0.3 * t, cl_c, BOX_HW, BOX_HH, COOL_C, casts=False)
    hot = molecules(2, 16, speed_dist(t, 0.3, 1.4, 0.3, 1.6), hot_c, BOX_HW, BOX_HH, lerpc(COOL_C, HOT_C, heat),
                    escape=[(te + 0.15 + 0.22 * k, 0) for k in range(6)], t=t, casts=False)
    base = [obj(TABLE, (0, -0.15, 0)), obj(PLATE, (1.0, 0, 0)), obj(COASTER, (-1.0, 0, 0))]
    render(fr, cam, base + cool + hot)
    glow_at(fr, cam, (1.0, 0.14, 0.5), 50, (255, 90, 40), 0.25 * heat * (0.9 + 0.1 * math.sin(t * 9)))
    nrm = [np.array(n, float) for _, n in FACES]
    for c in (cl_c, hot_c):
        glass(fr, cam, box_corners(BOX_HW, BOX_HH) + c, nrm, True, False)
    render(fr, cam, cool + hot, shadows=False)
    for c in (cl_c, hot_c):
        glass(fr, cam, box_corners(BOX_HW, BOX_HH) + c, nrm, True, True)
    label(fr, cam, 'cool air', (-1.0, PLATE_TOP + 2 * BOX_HH + 0.05, -BOX_HW), (120, 190, 255), clamp((t - 0.3) / 0.3), 260)
    label(fr, cam, 'hot air', (1.0, PLATE_TOP + 2 * BOX_HH + 0.05, -BOX_HW), (255, 150, 80), clamp((t - 0.6) / 0.3), 260)
    header(fr, ST['label']); kinetic_captions(fr, t, TM); return fr

# ---------- seesaw: same-size boxes of cool vs hot air ----------
PIV_Y = 1.0
def wedge(col, w=0.9, h=PIV_Y, d=0.7):
    v = [(-w / 2, 0, -d / 2), (w / 2, 0, -d / 2), (0, h, -d / 2), (-w / 2, 0, d / 2), (w / 2, 0, d / 2), (0, h, d / 2)]
    f = [(0, 2, 1), (3, 4, 5), (0, 1, 4), (0, 4, 3), (1, 2, 5), (1, 5, 4), (0, 3, 5), (0, 5, 2)]
    return Mesh(v, f, col).orient()
PIVOT = wedge(hexc('#6b5bd6'))
PLANK = xform(box(hexc('#c98a4a'), 4.6, 0.12, 0.9), (0, 0.06, 0))
CUBE_HW, CUBE_X = 0.55, 1.4
BG3 = gradient([(0, '#7cc6ff'), (0.6, '#cfeaff'), (1, '#eef8ff')])

def s3(t, TM):
    fr = BG3.copy(); motes(fr, t, 9, 24, (255, 255, 255), True, (3, 7))
    tgt = np.array((0, 1.35, 0)); cam = Cam((0, 2.9, 10.6), tgt, fov=50)
    th = 0.27 * bounce((t - 0.7) / 1.1)
    R = _rot(0, 0, th); P0 = np.array((0, PIV_Y, 0))
    def W_(p): return R @ np.array(p, float) + P0
    cool_c = W_((-CUBE_X, 0.12 + CUBE_HW, 0)); hot_c = W_((CUBE_X, 0.12 + CUBE_HW, 0))
    def mols(seed, n, centre, col, sp):
        out = []
        for o in molecules(seed, n, sp * t, (0, 0, 0), CUBE_HW, CUBE_HW, col):
            out.append(obj(o[0], tuple(R @ np.array(o[1]) + centre), (0, 0, 0), o[3]))
        return out
    cool = mols(3, 14, cool_c, COOL_C, 0.3); hot = mols(4, 6, hot_c, HOT_C, 1.6)
    base = [obj(TABLE3, (0, -0.15, 1.0)), obj(PIVOT), obj(PLANK, tuple(P0), (0, 0, th))]
    render(fr, cam, base + cool + hot)
    nrm = [R @ np.array(n, float) for _, n in FACES]
    cc = [(R @ c) + cool_c for c in box_corners(CUBE_HW, CUBE_HW)]; hc = [(R @ c) + hot_c for c in box_corners(CUBE_HW, CUBE_HW)]
    for c in (cc, hc): glass(fr, cam, c, nrm, False, False)
    render(fr, cam, cool + hot, shadows=False)
    for c in (cc, hc): glass(fr, cam, c, nrm, False, True)
    label(fr, cam, 'cool air', tuple(W_((-CUBE_X, 0.12 + 2 * CUBE_HW, -CUBE_HW))), (40, 110, 220), clamp((t - 0.2) / 0.3), 230)
    label(fr, cam, 'hot air', tuple(W_((CUBE_X, 0.12 + 2 * CUBE_HW, -CUBE_HW))), (235, 90, 40), clamp((t - 0.2) / 0.3), 230)
    header(fr, ST['label']); kinetic_captions(fr, t, TM); return fr

# ---------- lift-off ----------
def up_arrow(fr, x, y, length, col, a):
    if a <= 0: return
    ov = fr.copy(); cv2.arrowedLine(ov, (int(x), int(y + length)), (int(x), int(y)), col, 12, L, tipLength=0.35)
    cv2.addWeighted(ov, a, fr, 1 - a, 0, fr)

def s4(t, TM):
    fr = np.zeros((H, W, 3), np.uint8)
    cam = Cam((0, 2.4, 17.5), (0, 3.4, 0), fov=50)
    t0 = 0.9; d = max(0, t - t0)
    y = 3.2 * (1 - math.exp(-0.32 * d * d)) if d > 0 else 0
    by = y + (0.03 * math.sin(t * 25) * clamp((t0 - t) / 0.3) if t < t0 else 0)
    extra = balloon_objs((0, max(0, by), 0), t, 0.9, rot=0.4 + t * 0.12) + \
        bg_balloons(t, [(-7, 9.5 + 0.25 * t, -24, 0.9, 0.5), (8, 6.5 + 0.2 * t, -30, 1.0, 1.8)])
    countryside(fr, cam, t, extra)
    birds_2d(fr, t, 5, 3, 470)
    a = clamp((t - 0.5) / 0.4)
    base = cam.project(np.array([(0, max(0, by), 0), (0, max(0, by) + MOUTH + 1.75, 0)], np.float32))
    bx, byp = base[0][:2]; mid_y = base[1][1]
    for k, dx in enumerate((-250, 250)):
        ph = ((t * 0.8 + k * 0.5) % 1.0)
        up_arrow(fr, bx + dx, mid_y + 140 - ph * 160, 150, (60, 140, 255), a * math.sin(ph * math.pi))
    if by > 0.3:
        for k, dx in enumerate((-60, 60)):
            ph = ((t * 0.9 + k * 0.4) % 1.0); yy = byp + 60 + 140 * (1 - ph)
            if yy + 120 < 1385: up_arrow(fr, bx + dx, yy, 110, (60, 140, 255), a * math.sin(ph * math.pi))
    header(fr, ST['label']); kinetic_captions(fr, t, TM); return fr

# ---------- descent at golden hour ----------
GOLD = lambda: sun_sky(top='#ff8f6b', mid='#ffc58a', bottom='#fff0d0', sun=(860, 640), sun_col=(255, 220, 160))
def s5(t, TM):
    fr = np.zeros((H, W, 3), np.uint8)
    cam = Cam((-3, 15.5, 16), (0, 11.6, 0), fov=50)
    by = 10.7 - 1.8 * ease((t - 0.3) / (TM['dur'] - 0.3))
    extra = balloon_objs((0, by, 0), t, 0.0, rot=0.6 + t * 0.1, casts=False) + \
        bg_balloons(t, [(-9, 8.5, -28, 1.0, 1.0), (-14, 5, -26, 1.1, 2.2), (-24, 12, -42, 1.2, 0.4)])
    countryside(fr, cam, 0.0, extra, sky=GOLD(), fog=(255, 226, 190))   # clouds hold still (none drift in at the edge)
    vent = clamp((t - 0.6) / 0.4) * (1 - clamp((t - 4.2) / 0.8))
    if vent > 0:
        smoke_column(fr, cam, (0, by + TOP_Y + 0.05, 0), t, rate=5, life=1.6, rise=1.2, grow=0.45, r0=0.2,
                     col=(255, 250, 240), alpha=0.75 * vent, drift=(0.2, 0, 0), seed=3, max_y=by + TOP_Y + 1.9)
    header(fr, ST['label']); kinetic_captions(fr, t, TM); return fr

STAR = star4(hexc('#ffd88a'), 1.0, 0.35)
def s6(t):
    fr = gradient([(0, '#2a1650'), (1, '#c2557a')]); motes(fr, t, 6, 50, (255, 220, 150), True, (2, 6))
    cam = Cam((0, 0, 6), (0, 0, 0))
    render(fr, cam, [obj(STAR, (0, 1.2, 0), (0.25, 0.6 * math.sin(t * 2.2), 0), 0.85 * bounce(t / 0.6))], ambient=0.7, diffuse=0.45, shadows=False)
    pop(fr, text_layer('Follow', 70, (255, 255, 255), FB), 540, 920, t, 0.2)
    pop(fr, text_layer('WHYZZLE', 160, (255, 214, 140), FB, stroke=8, scol=(30, 20, 60)), 540, 1060, t, 0.4)
    pop(fr, text_layer('for something new every day.', 56, (240, 225, 255), FM), 540, 1190, t, 0.7)
    return fr

def build(TM):
    return [s0, lambda t: s1(t, TM[1]), lambda t: s2(t, TM[2]), lambda t: s3(t, TM[3]),
            lambda t: s4(t, TM[4]), lambda t: s5(t, TM[5]), s6]
