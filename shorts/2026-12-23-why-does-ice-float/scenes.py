import math, random, numpy as np, cv2
from lib import *
from lib3d import *

MOOD = 'upbeat'; MUSIC_VOL = 0.2
SAME_VIEW = set()
SFX = [(1, 1, 'pop'), (2, 1, 'whoosh'), (3, 1, 'pop'), (4, 1, 'pop')]
SFX_VOL = 0.4
ST = SERIES['how-it-works']

ICE, ICE2 = hexc('#e4f6ff'), hexc('#bfe6fb')
WATER = hexc('#5cc6f7')
WAX, WAX_SOLID = hexc('#ffb547'), hexc('#fff4dc')


# ---------- helpers ----------
def proj(cam, p): return cam.project(np.array([p], np.float32))[0]

def callout(fr, txt, col, pt, lx, ly, a, size=50):
    """Label at (lx, ly) with a leader line from the label's edge to pt."""
    if a <= 0: return
    img = text_layer(txt, size, col, FB, stroke=6, scol=(10, 10, 30))
    cx = clamp(lx, img.shape[1] / 2 + 30, W - img.shape[1] / 2 - 30)
    ov = fr.copy()
    end_y = ly + (img.shape[0] / 2 - 4 if pt[1] > ly else -img.shape[0] / 2 + 4)
    cv2.line(ov, (int(cx), int(end_y)), (int(pt[0]), int(pt[1])), col, 6, L)
    cv2.circle(ov, (int(pt[0]), int(pt[1])), 11, col, -1, L)
    cv2.addWeighted(ov, a, fr, 1 - a, 0, fr)
    paste(fr, img, cx, ly, a)

def radial(m):
    """Orient lathe faces radially (tall lathes flip with Mesh.orient())."""
    ymid = (m.v[:, 1].min() + m.v[:, 1].max()) / 2
    for i, (a, b, c) in enumerate(m.f):
        p = m.v[[a, b, c]]; cen = p.mean(0); n = np.cross(p[1] - p[0], p[2] - p[0])
        ref = np.array([cen[0], 0, cen[2]])
        if np.linalg.norm(ref) < 1e-3 or abs(n[1]) > 0.95 * np.linalg.norm(n): ref = np.array([0, cen[1] - ymid, 0])
        if np.dot(n, ref) < 0: m.f[i] = (a, c, b)
    return m

def flat(mesh, col):
    """Unlit single-colour copy (for masks)."""
    m = Mesh(mesh.v.copy(), mesh.f.copy(), col); m.e[:] = True; return m

def tabletop(c1, c2, size=24, n=30, y=0.0):
    return grid(n, n, size, size, lambda x, z: y, lambda p: c1 if (int((p[0] + 50) / 0.8) % 2) else c2, seed=3)

def snow(fr, t, seed=0, n=45):
    motes(fr, t, seed, n, (255, 255, 255), False, (3, 7))


# ---------- glass with see-through liquid ----------
def glass_mesh(r0, r1, h):
    return radial(lathe([(r0, 0), (r0 + 0.03, 0.04)] + [(lerp(r0 + 0.03, r1, k / 6), 0.04 + (h - 0.04) * k / 6) for k in range(1, 7)],
                        24, (235, 245, 252), cap_top=False))

def liquid_mesh(r0, r1, h, level, col):
    ry = lambda y: lerp(r0 + 0.03, r1, (y - 0.04) / (h - 0.04)) - 0.035
    ys = [0.06 + (level - 0.06) * k / 5 for k in range(6)]
    return radial(lathe([(ry(y), y) for y in ys], 24, col))

def glass_scene(fr, cam, base, solids, liquid, liq_alpha, glass, gpos, rim_r, rim_h):
    """base: opaque background objs; solids: objs inside the liquid; liquid/glass: meshes at gpos."""
    render(fr, cam, base + solids)
    # where the liquid is the front-most surface (submerged solids get tinted, ones above it don't)
    mask = np.zeros_like(fr)
    render(mask, cam, [obj(flat(liquid, (255, 255, 255)), gpos, casts=False)] +
           [(flat(o[0], (0, 0, 0)), o[1], o[2], o[3], False) for o in solids], shadows=False)
    m = mask[:, :, 0] > 128
    lay = fr.copy(); render(lay, cam, [obj(liquid, gpos, casts=False)], ambient=0.75, diffuse=0.4, shadows=False)
    fr[m] = (fr[m] * (1 - liq_alpha) + lay[m] * liq_alpha).astype(np.uint8)
    # glass: faint body + bright rim + highlight streaks
    gl = fr.copy(); render(gl, cam, [obj(glass, gpos, casts=False)], ambient=1.0, diffuse=0.1, shadows=False)
    gm = np.zeros_like(fr); render(gm, cam, [obj(flat(glass, (255, 255, 255)), gpos, casts=False)], shadows=False)
    g = gm[:, :, 0] > 128
    fr[g] = (fr[g] * 0.86 + gl[g] * 0.14).astype(np.uint8)
    ov = fr.copy()
    rim = cam.project(np.array([[gpos[0] + rim_r * math.cos(a), gpos[1] + rim_h, gpos[2] + rim_r * math.sin(a)]
                                for a in np.linspace(0, 2 * math.pi, 64)], np.float32))
    cv2.polylines(ov, [np.round(rim[:, :2]).astype(np.int32)], True, (255, 255, 255), 4, L)
    for ang, wd in ((2.35, 14), (2.0, 6), (0.75, 5)):
        a = math.pi - ang
        pts = cam.project(np.array([[gpos[0] + r * math.cos(a), gpos[1] + y, gpos[2] + r * math.sin(a)]
                                    for r, y in ((lerp(rim_r * 0.93, rim_r, 0.15), rim_h * 0.15), (rim_r, rim_h * 0.88))], np.float32))
        cv2.line(ov, tuple(np.round(pts[0, :2]).astype(int)), tuple(np.round(pts[1, :2]).astype(int)), (255, 255, 255), wd, L)
    cv2.addWeighted(ov, 0.45, fr, 0.55, 0, fr)


def ice_cube(seed, s=0.4):
    b = box(ICE, s, s, s)
    for i in range(len(b.c)): b.c[i] = ICE if i % 3 else ICE2
    return b


# ---------- s0: glass of ice water (title) ----------
GR0, GR1, GH = 0.82, 0.9, 2.4
LEVEL = 1.85
GLASS = glass_mesh(GR0, GR1, GH)
WATER_M = liquid_mesh(GR0, GR1, GH, LEVEL, WATER)
CUBES = [(ice_cube(1), (-0.27, 0.12), 0.3), (ice_cube(2), (0.29, -0.14), 1.4), (ice_cube(3), (0.02, -0.42), 2.6)]
TABLE0 = tabletop(hexc('#e6b98c'), hexc('#e2b487'))
LEMON = merge(xform(cylinder(hexc('#ffe066'), 0.42, 0.08, 14), (0, 0, 0)), xform(cylinder(hexc('#fff6c9'), 0.36, 0.085, 14), (0, 0.005, 0)))

def cubes_at(t, scale=1.0):
    out = []
    for i, (m, (x, z), ph) in enumerate(CUBES):
        bob = 0.025 * math.sin(t * 2.2 + ph)
        out.append(obj(m, (x, LEVEL - 0.4 * 0.42 + bob, z), (0.06 * math.sin(t + ph), ph + 0.25 * math.sin(t * 0.7 + ph), 0.05 * math.cos(t * 1.3 + ph)), scale, casts=False))
    return out

def s0(t):
    fr = gradient([(0, '#8ec9ff'), (0.6, '#d8ecff'), (1, '#f4f9ff')]); snow(fr, t, 1, 40)
    cam = Cam((0, 3.1, 8.2 - 0.3 * ease(t / 2.6)), (0, 0.9, 0), fov=42)
    render(fr, cam, [obj(TABLE0, casts=False)]); shadow(fr, cam, 0.3, -0.25, 1.05, 0.0, 0.3)
    glass_scene(fr, cam, [], cubes_at(t), WATER_M, 0.68, GLASS, (0, 0, 0), GR1, GH)
    header(fr, ST['label'], clamp(t / 0.3))
    pop(fr, text_layer('Why does ice', 76, (255, 255, 255), FB, stroke=8, scol=(20, 40, 80), maxw=1040), 540, 1340, t, 0.3)
    pop(fr, text_layer('FLOAT?', 170, (120, 220, 255), FB, stroke=12, scol=(14, 40, 90)), 540, 1520, t, 0.8, 0.45)
    return fr


# ---------- s1: solid wax sinks in melted wax ----------
BR0, BR1, BH = 0.95, 0.97, 2.3
WAX_LEVEL = 1.7
BEAKER = glass_mesh(BR0, BR1, BH)
WAX_M = liquid_mesh(BR0, BR1, BH, WAX_LEVEL, WAX)
CHUNK = box(WAX_SOLID, 0.5, 0.42, 0.5)
for _i in range(len(CHUNK.c)): CHUNK.c[_i] = WAX_SOLID if _i % 4 else hexc('#ffeac0')
TABLE1 = tabletop(hexc('#f2d2b4'), hexc('#efcdae'))
CANDLE = merge(cylinder(hexc('#ff8fa3'), 0.22, 0.9, 12), xform(cylinder(hexc('#333344'), 0.02, 0.12, 5), (0, 0.9, 0)))

def chunk_y(t, t0):
    """Drops in from above, splashes in, sinks slowly and rests on the beaker floor."""
    top = BH + 0.45; floor = 0.06 + 0.21
    if t < t0: return None
    d = t - t0
    if d < 0.3: return lerp(top, WAX_LEVEL, (d / 0.3) ** 2)
    k = ease((d - 0.3) / 1.5); return lerp(WAX_LEVEL, floor, k)

def s1(t, TM):
    fr = gradient([(0, '#ffcf9e'), (1, '#fff0de')]); motes(fr, t, 3, 30, (255, 240, 220), True, (3, 7))
    cam = Cam((0.5, 3.1, 8.4 - 0.3 * ease(t / TM['dur'])), (0, 0.95, 0), fov=42)
    t0 = TM['caps'][1][1] - 0.2
    y = chunk_y(t, t0)
    solids = [] if y is None else [obj(CHUNK, (0.05, y, 0.0), (0, 0.5, 0), 1.0, casts=False)]
    render(fr, cam, [obj(TABLE1, casts=False)]); shadow(fr, cam, 0.3, -0.25, 1.12, 0.0, 0.3)
    glass_scene(fr, cam, [], solids, WAX_M, 0.66, BEAKER, (0, 0, 0), BR1, BH)
    a = clamp((t - 0.4) / 0.3)
    callout(fr, 'melted wax', (255, 255, 255), proj(cam, (-0.55, 1.0, 0.75)), 250, 470, a)
    if y is not None and y < WAX_LEVEL:
        callout(fr, 'solid wax', (255, 236, 170), proj(cam, (0.3, y + 0.15, 0.25)), 830, 470, clamp((t - t0 - 0.5) / 0.3))
    header(fr, ST['label']); kinetic_captions(fr, t, TM); return fr


# ---------- s2: ice tray, water expands as it freezes ----------
CELL, WALL, TH, NX, NZ = 0.7, 0.08, 0.5, 3, 2
TW, TD = NX * CELL + (NX + 1) * WALL, NZ * CELL + (NZ + 1) * WALL
TRAY_C = hexc('#ff7088')
def tray():
    parts = [xform(box(TRAY_C, TW, 0.08, TD), (0, 0.04, 0))]
    for i in range(NX + 1):
        x = -TW / 2 + WALL / 2 + i * (CELL + WALL); parts.append(xform(box(TRAY_C, WALL, TH, TD), (x, TH / 2, 0)))
    for j in range(NZ + 1):
        z = -TD / 2 + WALL / 2 + j * (CELL + WALL); parts.append(xform(box(TRAY_C, TW, TH, WALL), (0, TH / 2, z)))
    return merge(*parts)
TRAY = tray()
CELLS = [(-TW / 2 + WALL + CELL / 2 + i * (CELL + WALL), -TD / 2 + WALL + CELL / 2 + j * (CELL + WALL)) for j in range(NZ) for i in range(NX)]
TABLE2 = tabletop(hexc('#a7b6ff'), hexc('#9dadf8'))
DOME = icosphere(ICE, 1, 1.0)
for _i in range(len(DOME.c)): DOME.c[_i] = ICE if _i % 3 else ICE2

def s2(t, TM):
    fr = gradient([(0, '#3d5bd8'), (1, '#9fb4ff')]); snow(fr, t, 4, 35)
    cam = Cam(orbit((0, 0.25, 0.05), 7.7 - 0.3 * ease(t / TM['dur']), 18, 46), (0, 0.25, 0.05), fov=44)
    tf = TM['caps'][1][1] + 0.35; k = ease((t - tf) / 1.0)
    objs = [obj(TABLE2, casts=False), obj(TRAY)]
    inner = CELL - 0.02
    for ci, (x, z) in enumerate(CELLS):
        kk = ease((t - tf - ci * 0.06) / 0.9)
        col = tuple(int(c) for c in lerpc(WATER, ICE, kk))
        h = lerp(0.40, 0.47, kk)
        b = box(col, inner, h, inner)
        for i in range(len(b.c)): b.c[i] = col if i % 3 or kk < 0.5 else ICE2
        objs.append(obj(b, (x, 0.08 + h / 2, z), casts=False))
        if kk > 0.02:
            objs.append(obj(DOME, (x, 0.08 + h - 0.005, z), (0, ci, 0), (inner / 2 * 0.98, 0.09 * kk, inner / 2 * 0.98), casts=False))
    render(fr, cam, objs)
    if 0 < t - tf < 1.6:
        d = t - tf; rng = random.Random(2)
        for i in range(9):
            x, z = rng.uniform(-1.1, 1.1), rng.uniform(-0.7, 0.7)
            puff(fr, cam, (x, 0.65 + d * 0.35, z), 0.18 + d * 0.15, (245, 250, 255), 0.35 * math.sin(math.pi * d / 1.6))
    callout(fr, 'about 9% bigger!', (255, 236, 120), proj(cam, (CELLS[2][0], 0.08 + 0.47 + 0.07, CELLS[2][1])), 760, 500,
            clamp((t - tf - 0.9) / 0.3))
    header(fr, ST['label']); kinetic_captions(fr, t, TM); return fr


# ---------- s3: molecules lock into a honeycomb ----------
A = 0.8   # honeycomb bond length
D1 = np.array([0.0, 1.0, 0]) * A
D2 = np.array([math.cos(math.radians(210)), math.sin(math.radians(210)), 0]) * A
D3 = np.array([math.cos(math.radians(330)), math.sin(math.radians(330)), 0]) * A
OX, HY = hexc('#ff4d5a'), hexc('#f4f6ff')
O_M, H_M = icosphere(OX, 1, 0.18), icosphere(HY, 1, 0.095)
H_OFF = 0.17
LAT_Y = 1.2

def lattice():
    """Whole hexagons only: pick hex centres, molecules = their corners (A corners at 90/210/330 deg)."""
    a1, a2 = D1 - D2, D1 - D3; cents, mols = [], {}
    for i in range(-6, 7):
        for j in range(-6, 7):
            c = i * a1 + j * a2 + np.array([0, LAT_Y, 0])
            corners = [(('A' if k % 2 == 0 else 'B'), c + A * np.array([math.cos(math.radians(90 + 60 * k)), math.sin(math.radians(90 + 60 * k)), 0])) for k in range(6)]
            if all(abs(p[0]) <= 2.15 and LAT_Y - 2.05 <= p[1] <= LAT_Y + 2.05 for _, p in corners):
                cents.append(c)
                for kind, p in corners: mols[(round(float(p[0]), 2), round(float(p[1]), 2))] = (kind, p)
    return list(mols.values()), cents
MOLS, HEX_CENTERS = lattice()
_pos = np.array([p for _, p in MOLS])

def h_dirs(kind):
    if kind == 'A': return [D1 / A, D2 / A]
    return [-D3 / A, np.array([0, 0, -1.0])]

def rotm(ax, ay, az):
    cx, sx, cy, sy, cz, sz = math.cos(ax), math.sin(ax), math.cos(ay), math.sin(ay), math.cos(az), math.sin(az)
    return np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]) @ np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]]) @ np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])

def mol_state(t, t_lock):
    k = ease((t - t_lock) / 1.3); out = []
    for i, (kind, p) in enumerate(MOLS):
        rng = random.Random(i)
        ph = [rng.uniform(0, 6.28) for _ in range(5)]
        jit = np.array([math.sin(t * 2.6 + ph[0]), math.sin(t * 2.2 + ph[1]), 0]) * 0.06 * (1 - k)
        pos = p * lerp(0.82, 1.0, k) + jit
        R = rotm(1.2 * math.sin(t * 1.7 + ph[2]) * (1 - k), 1.2 * math.sin(t * 1.3 + ph[3]) * (1 - k), (2.0 * math.sin(t * 1.1 + ph[4]) + ph[4]) * (1 - k))
        hs = [pos + R @ (d * H_OFF) for d in h_dirs(kind)]
        out.append((pos, hs))
    return out, k

def s3(t, TM):
    fr = gradient([(0, '#0b1f4d'), (1, '#1f4f9a')]); motes(fr, t, 7, 40, (150, 210, 255), True, (2, 5))
    cam = Cam((0, 1.1, 10.2 - 0.4 * ease(t / TM['dur'])), (0, 1.1, 0), fov=50)
    t_lock = TM['caps'][1][1] + 0.1
    st, k = mol_state(t, t_lock)
    # empty-space glow in each hexagon (after it forms)
    ga = clamp((t - TM['caps'][2][1] - 0.1) / 0.4)
    if ga > 0:
        ov = fr.copy()
        for c in HEX_CENTERS:
            pts = cam.project(np.array([c + np.array([math.cos(a), math.sin(a), 0]) * A * 0.72 for a in np.radians(np.arange(0, 360, 60))], np.float32))
            cv2.fillPoly(ov, [np.round(pts[:, :2]).astype(np.int32)], (120, 230, 255), L)
        cv2.addWeighted(ov, 0.22 * ga * (0.85 + 0.15 * math.sin(t * 5)), fr, 1 - 0.22 * ga, 0, fr)
    objs = []
    for pos, hs in st:
        objs.append(obj(O_M, tuple(pos), casts=False))
        for h in hs: objs.append(obj(H_M, tuple(h), casts=False))
    # bonds that lock them together (dashed, from each H to the neighbour it points at)
    if k > 0.9:
        ba = clamp((t - t_lock - 1.2) / 0.3); ov = fr.copy()
        for i, (pos, hs) in enumerate(st):
            for d, h in zip(h_dirs(MOLS[i][0]), hs):
                if abs(d[2]) > 0.5: continue
                tgt = pos + d * A
                if not any(np.linalg.norm(tgt - q[0]) < 0.1 for q in st): continue
                a2, b2 = proj(cam, tuple(h + d * 0.15)), proj(cam, tuple(tgt - d * 0.3))
                for s in np.arange(0, 1, 0.25):
                    p0 = (int(lerp(a2[0], b2[0], s)), int(lerp(a2[1], b2[1], s)))
                    p1 = (int(lerp(a2[0], b2[0], s + 0.13)), int(lerp(a2[1], b2[1], s + 0.13)))
                    cv2.line(ov, p0, p1, (255, 240, 160), 5, L)
        cv2.addWeighted(ov, ba, fr, 1 - ba, 0, fr)
    render(fr, cam, objs, ambient=0.7, diffuse=0.45, shadows=False)
    if ga > 0 and HEX_CENTERS:
        c = min(HEX_CENTERS, key=lambda c: abs(c[0] - 0.7) + abs(c[1] - 2.4))
        callout(fr, 'empty space', (140, 235, 255), proj(cam, tuple(c)), 800, 330, ga)
    header(fr, ST['label']); kinetic_captions(fr, t, TM); return fr


# ---------- s4: iceberg, split view at the waterline ----------
def iceberg():
    prof = [(0.25, -2.7), (1.3, -2.35), (2.05, -1.6), (2.2, -0.8), (1.85, -0.15), (1.2, 0.15), (0.7, 0.4), (0.28, 0.66)]
    m = radial(lathe(prof, 10, ICE, 5, 0.1, cap_top=False))
    apex = len(m.v); m.v = np.vstack([m.v, np.array([[0.03, 0.82, 0.0]], np.float32)])
    base = (len(prof) - 1) * 10
    m.f = np.vstack([m.f, np.array([(apex, base + (i + 1) % 10, base + i) for i in range(10)], np.int32)])
    m.c = np.vstack([m.c, np.repeat(m.c[:1], 10, 0)]); m.e = np.concatenate([m.e, np.zeros(10, bool)])
    m.v[:, 2] *= 0.75
    def col(p): return ICE if p[1] > -0.1 and (int(p[0] * 7 + p[1] * 5) % 3) else (ICE2 if p[1] > -0.1 else hexc('#a8dcf5'))
    return radial(m.paint(col))
BERG = iceberg()
FARBERGS = [obj(xform(radial(lathe([(1.6, -0.6), (1.0, 0.3), (0.4, 0.8), (0.02, 1.0)], 7, ICE, 30 + i, 0.08)), scale=s), (x, 0, z), (0, i, 0), casts=False)
            for i, (x, z, s) in enumerate([(-9, -28, 1.6), (11, -34, 2.2), (4.5, -40, 1.3)])]
CLOUDS4 = [(cloud(60 + i, s), x, y, z) for i, (x, y, z, s) in enumerate([(-4.2, 6.6, -26, 1.3), (5.5, 8.4, -32, 1.6)])]
def fish_mesh(col):
    body = radial(lathe([(0.001, -0.45), (0.16, -0.25), (0.2, 0.0), (0.13, 0.25), (0.001, 0.42)], 8, col))
    body.v[:, 2] *= 0.55
    tail = Mesh([(0, -0.42, 0), (0.2, -0.68, 0.0), (-0.2, -0.68, 0.0)], [(0, 1, 2), (0, 2, 1)], col)
    eye = icosphere((30, 30, 40), 0, 0.045)
    m = merge(body, tail, xform(eye, (0.06, 0.22, 0.09)), xform(eye, (-0.06, 0.22, -0.09)))
    m.v = m.v[:, [1, 0, 2]] * np.array([1, 1, 1], np.float32)   # long axis along x (nose +x)
    m.v[:, 1] *= 1.0
    return m
FISH = [fish_mesh(hexc(c)) for c in ('#ffb03a', '#ff7a59', '#ffd24a')]

EYE4, TGT4 = (0, 0.0, 9.0), (0, -0.95, 0)
def s4(t, TM):
    cam = Cam(EYE4, TGT4, fov=50)
    hy = int(round(proj(cam, (0, 0, -1e4))[1]))
    fr = np.zeros((H, W, 3), np.uint8)
    fr[:hy] = sun_sky('#5fb4f0', '#a7d8f5', '#e8f6ff', sun=(820, 300))[:hy]
    sea = gradient([(0, '#3aa7d8'), (0.5, '#1d6fae'), (1, '#0d3f78')]); fr[hy:] = sea[hy:]
    # light rays
    ov = fr.copy()
    for i in range(5):
        x = 120 + i * 230 + 40 * math.sin(t * 0.6 + i)
        cv2.fillPoly(ov, [np.array([[x, hy], [x + 70, hy], [x - 140, H], [x - 320, H]], np.int32)], (120, 200, 240), L)
    cv2.addWeighted(ov, 0.15, fr, 0.85, 0, fr)
    bob = 0.05 * math.sin(t * 1.6)
    objs = [obj(BERG, (0, bob, 0), (0.0, 0.3, 0.02 * math.sin(t * 1.1)), 0.88, casts=False)] + \
           [obj(c, (x + t * 0.15, y, z), casts=False) for c, x, y, z in CLOUDS4]
    for i, (fx, fy, fz, sp) in enumerate([(-3.0, -2.5, 1.5, 1), (2.9, -1.9, 2.0, -1), (-2.6, -1.2, 2.4, 1)]):
        objs.append(obj(FISH[i], (fx + 0.25 * math.sin(t * 0.9 + i), fy + 0.06 * math.sin(t * 2 + i), fz), (0, 0 if sp > 0 else math.pi, 0.12 * math.sin(t * 3 + i)), 0.75, casts=False))
    render(fr, cam, objs, ambient=0.62, diffuse=0.5, shadows=False)
    # underwater tint over everything below the waterline
    under = fr[hy:].astype(np.float32); tint = sea[hy:].astype(np.float32)
    fr[hy:] = (under * 0.6 + tint * 0.4).astype(np.uint8)
    # waterline
    xs = np.arange(0, W + 1, 12)
    pts = np.stack([xs, hy + 4 * np.sin(xs / 45 + t * 3)], 1).astype(np.int32)
    cv2.polylines(fr, [pts], False, (240, 250, 255), 5, L)
    birds_2d(fr, t, 5, 3, 300)
    a = clamp((t - TM['caps'][1][1] - 0.6) / 0.3)
    lc = proj(cam, (0, -1.35, 1.0))
    if a > 0:
        paste(fr, text_layer('about 90%', 76, (255, 255, 255), FB, stroke=7, scol=(10, 40, 90)), lc[0], lc[1] - 45, a)
        paste(fr, text_layer('hides underwater', 56, (200, 240, 255), FB, stroke=6, scol=(10, 40, 90)), lc[0], lc[1] + 30, a)
    header(fr, ST['label']); kinetic_captions(fr, t, TM); return fr


# ---------- s5: frozen lake cutaway (sliced at z = 0) ----------
LX = 2.2            # lake half-width
BED, SURF = -2.3, 0.0
ICE_BOT, ICE_TOP = -0.3, 0.04
LAND_TOP = 0.45
DEPTH = 3.4
def slab(col, x0, x1, y0, y1, z0=-DEPTH, z1=0.0, seg=0.8):
    """Box split into short segments along x (long faces break depth interpolation)."""
    n = max(1, int(math.ceil((x1 - x0) / seg))); out = []
    for i in range(n):
        a, b = lerp(x0, x1, i / n), lerp(x0, x1, (i + 1) / n)
        out.append(obj(box(hexc(col) if isinstance(col, str) else col, b - a, y1 - y0, z1 - z0), ((a + b) / 2, (y0 + y1) / 2, (z0 + z1) / 2)))
    return out
def snowy_pine(seed, s=1.0):
    rng = random.Random(seed); g = hexc(rng.choice(['#2f7d5a', '#2a6e52', '#358a63']))
    parts = [cylinder(hexc('#6b4a2e'), 0.07, 0.3, 6)]
    for k, (r, y, h) in enumerate([(0.45, 0.25, 0.55), (0.36, 0.55, 0.5), (0.26, 0.85, 0.45)]):
        parts.append(xform(cone(g, r, h, 8), (0, y, 0)))
        parts.append(xform(cone(hexc('#f6fbff'), r * 0.55, h * 0.45, 8), (0, y + h * 0.55, 0)))
    return xform(merge(*parts), scale=s)
LAKE = (slab('#5b4636', -3.2, 3.2, BED - 0.9, BED - 0.12) + slab('#d9c08a', -LX, LX, BED - 0.12, BED) +
        slab('#6d5440', -3.2, -LX, BED - 0.12, BED) + slab('#6d5440', LX, 3.2, BED - 0.12, BED) +
        slab('#6d5440', -3.2, -LX, BED, LAND_TOP) + slab('#6d5440', LX, 3.2, BED, LAND_TOP) +
        slab('#f4f9ff', -3.2, -LX, LAND_TOP, LAND_TOP + 0.12) + slab('#f4f9ff', LX, 3.2, LAND_TOP, LAND_TOP + 0.12) +
        slab('#163f7a', -LX, LX, BED, SURF, -DEPTH, -DEPTH + 0.1) +        # back wall of the water
        slab(ICE, -LX, LX, ICE_BOT, ICE_TOP))
LAKE_DECOR = [obj(snowy_pine(i, s), (x, LAND_TOP + 0.12, z)) for i, (x, z, s) in enumerate([(-2.75, -0.7, 0.8), (-2.6, -2.5, 1.0), (2.7, -1.2, 0.9), (2.8, -2.8, 0.75)])] + \
             [obj(rock(hexc('#8a8f99'), 50 + i, 0.18, 0, 0.3), (x, BED + 0.1, z)) for i, (x, z) in enumerate([(-1.5, -2.6), (0.9, -2.9), (1.8, -1.6)])] + \
             [obj(xform(cone(hexc('#3fa66a'), 0.09, h, 5), (0, 0, 0)), (x, BED, z)) for x, z, h in [(-1.9, -2.2, 0.7), (-1.75, -2.5, 0.55), (1.3, -2.4, 0.8), (1.45, -2.0, 0.6), (-0.4, -3.0, 0.5)]]

def s5(t, TM):
    fr = gradient([(0, '#b9c8ff'), (1, '#eef2ff')]); snow(fr, t, 9, 50)
    tgt = (0, -1.25, -1.5)
    cam = Cam(orbit(tgt, 15.6 - 0.5 * ease(t / TM['dur']), 0, 15), tgt, fov=50)
    objs = list(LAKE) + LAKE_DECOR
    for i, (y, z, sp, ph) in enumerate([(-1.0, -1.2, 0.55, 0.0), (-1.7, -2.2, 0.4, 2.0), (-1.35, -0.6, 0.5, 4.0)]):
        u = (t * sp * 0.25 + ph / 6.28) % 1.0          # swim back and forth, turning at the ends
        x = 1.35 * math.sin(2 * math.pi * u); dirn = math.cos(2 * math.pi * u)
        yaw = math.pi * (1 - (math.copysign(abs(dirn) ** 0.35, dirn) + 1) / 2)   # smooth turn at each end
        objs.append(obj(FISH[i], (x, y + 0.05 * math.sin(t * 2 + i), z), (0, yaw, 0.1 * math.sin(t * 3 + i)), 0.7, casts=False))
    render(fr, cam, objs)
    # front of the water: see-through blue
    q = cam.project(np.array([(-LX, BED, 0), (LX, BED, 0), (LX, ICE_BOT, 0), (-LX, ICE_BOT, 0)], np.float32))
    ov = fr.copy(); cv2.fillPoly(ov, [np.round(q[:, :2]).astype(np.int32)], (70, 170, 235), L)
    cv2.addWeighted(ov, 0.3, fr, 0.7, 0, fr)
    a1 = clamp((t - 0.6) / 0.3)
    callout(fr, 'ice lid', (255, 255, 255), proj(cam, (-0.9, (ICE_BOT + ICE_TOP) / 2, 0)), 300, 400, a1, 58)
    a2 = clamp((t - TM['caps'][1][1] - 1.2) / 0.3)
    wc = proj(cam, (0, BED + 0.32, 0))
    pop(fr, text_layer('liquid water', 50, (225, 245, 255), FB, stroke=6, scol=(10, 30, 70)), wc[0], wc[1], t, TM['caps'][1][1] + 1.2)
    header(fr, ST['label']); kinetic_captions(fr, t, TM); return fr


# ---------- s6: end card ----------
STAR = star4(hexc('#ffd88a'), 1.0, 0.35)
def s6(t):
    fr = gradient([(0, '#0e2a5c'), (1, '#2a6aa8')]); snow(fr, t, 6, 45)
    cam = Cam((0, 0, 6), (0, 0, 0))
    render(fr, cam, [obj(STAR, (0, 1.3, 0), (0.25, t * 2.2, 0), 0.85 * bounce(t / 0.6))], ambient=0.7, diffuse=0.45, shadows=False)
    pop(fr, text_layer('Follow', 70, (255, 255, 255), FB), 540, 920, t, 0.2)
    pop(fr, text_layer('WHYZZLE', 160, (255, 214, 140), FB, stroke=8, scol=(30, 20, 60)), 540, 1060, t, 0.4)
    pop(fr, text_layer('for something new every day.', 56, (220, 230, 255), FM), 540, 1190, t, 0.7)
    return fr

def build(TM):
    return [s0, lambda t: s1(t, TM[1]), lambda t: s2(t, TM[2]), lambda t: s3(t, TM[3]),
            lambda t: s4(t, TM[4]), lambda t: s5(t, TM[5]), s6]
