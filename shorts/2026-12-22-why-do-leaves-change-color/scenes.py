import math, random, numpy as np, cv2
from lib import *
from lib3d import *

MOOD = 'upbeat'; MUSIC_VOL = 0.2
SAME_VIEW = {2}          # shot 2 continues shot 1's branch view
SFX = [(3, 0.9, 'pop'), (5, 1, 'whoosh')]
SFX_VOL = 0.45
ST = SERIES['nature']

GREEN = [hexc('#3fae4a'), hexc('#4cbf55'), hexc('#2f9a45')]
OLIVE = hexc('#a9b43a')
YELLOW, GOLD, ORANGE = hexc('#ffd23a'), hexc('#ffb22e'), hexc('#ff8a26')
RED, CRIMSON = hexc('#e0362a'), hexc('#b8203a')
BARK, BARK2 = hexc('#6e4a2e'), hexc('#5a3b24')


# ---------- small helpers ----------
def proj(cam, p): return cam.project(np.array([p], np.float32))[0]
def unit(v): v = np.asarray(v, np.float32); return v / np.linalg.norm(v)
def mixc(a, b, k): return tuple(a[i] + (b[i] - a[i]) * k for i in range(3))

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
    """Orient a lathe mesh (axis = local y) outward face by face. Mesh.orient() uses the whole-mesh centroid,
    which flips side faces on tall tapered solids (trunks, long rods) and makes them render inside-out."""
    ymid = (m.v[:, 1].min() + m.v[:, 1].max()) / 2
    for i, (a, b, c) in enumerate(m.f):
        p = m.v[[a, b, c]]; cen = p.mean(0); n = np.cross(p[1] - p[0], p[2] - p[0])
        ref = np.array([cen[0], 0, cen[2]])
        if np.linalg.norm(ref) < 1e-3 or abs(n[1]) > 0.95 * np.linalg.norm(n): ref = np.array([0, cen[1] - ymid, 0])
        if np.dot(n, ref) < 0: m.f[i] = (a, c, b)
    return m

def rod(col, p0, p1, r0, r1=None, n=7):
    """Tapered cylinder from p0 to p1 (world coords)."""
    r1 = r0 if r1 is None else r1
    p0 = np.array(p0, np.float32); d = np.array(p1, np.float32) - p0; dh = unit(d)
    k = max(1, int(math.ceil(np.linalg.norm(d) / 0.35)))     # short rings: long faces break depth interpolation
    m = lathe([(lerp(r0, r1, i / k), i / k) for i in range(k + 1)], n, col)
    a = np.array([0, 0, 1.0]) if abs(dh[2]) < 0.9 else np.array([1.0, 0, 0])
    u = unit(np.cross(a, dh)); w = np.cross(u, dh)
    radial(m)
    m.v = (p0 + m.v[:, :1] * u + m.v[:, 1:2] * d + m.v[:, 2:3] * w).astype(np.float32)
    return m

def frame3(dirv, nrm):
    y = unit(dirv); z = np.asarray(nrm, np.float32); z = unit(z - np.dot(z, y) * y); x = np.cross(y, z)
    return x, y, z

def two_sided(v, f, c, meta):
    f = np.asarray(f); c = np.asarray(c, np.float32)
    return Mesh(v, np.concatenate([f, f[:, ::-1]]), np.concatenate([c, c])), np.concatenate([meta, meta])


# ---------- leaves ----------
def leaf_geom(length=1.0, width=0.36, nseg=7, ridge=0.05, curl=0.06):
    """Simple pointed leaf in local coords: base at origin, along +y, facing +z.
    Returns verts, faces, per-face meta [u along leaf, edge-ness 0..1, random]."""
    rng = random.Random(int(length * 100) + nseg)
    v, f, meta = [], [], []
    for k in range(nseg + 1):
        u = k / nseg; hw = width * math.sin(math.pi * u) ** 0.75 * (1 - 0.25 * u) + 1e-4
        y = u * length; rz = ridge * math.sin(math.pi * u)
        v += [(0, y, rz), (-hw, y + 0.04 * hw, -curl * hw), (hw, y + 0.04 * hw, -curl * hw)]
    for k in range(nseg):
        M, Lk, Rk = 3 * k, 3 * k + 1, 3 * k + 2; M2, L2, R2 = M + 3, Lk + 3, Rk + 3
        uc = (k + 0.5) / nseg
        for tri, e in (((M, Lk, L2), 0.85), ((M, L2, M2), 0.35), ((M, R2, Rk), 0.85), ((M, M2, R2), 0.35)):
            f.append(tri); meta.append((uc, e, rng.random()))
    return np.array(v, np.float32), f, np.array(meta, np.float32)

def maple_geom(size=1.0):
    """Five-lobed maple leaf, local coords: stem notch at origin, along +y, facing +z."""
    tips = [(0, 1.0), (55, 0.88), (-55, 0.88), (118, 0.6), (-118, 0.6)]
    pts = []
    for ang, r in tips:
        pts.append((ang, r)); pts.append((ang + 19, r * 0.78)); pts.append((ang - 19, r * 0.78))
    for a in (27, -27, 86, -86, 150, -150): pts.append((a, 0.46))
    pts.append((180, 0.12)); pts.sort()
    cy = 0.12; rng = random.Random(7)
    out = [((r * size * 0.62) * math.sin(math.radians(a)), cy * size + (r * size * 0.62) * math.cos(math.radians(a))) for a, r in pts]
    out[0] = (0.0, 0.0)          # 180°/−180° notch where the stem joins
    v = [(0, cy * size, 0.07 * size)]
    for x, y in out: v.append((0.45 * x, cy * size + 0.45 * (y - cy * size), 0.035 * size))
    for x, y in out: v.append((x, y, -0.01 * size))
    n = len(out); f, meta = [], []
    for i in range(n):
        j = (i + 1) % n; I, J, Oi, Oj = 1 + i, 1 + j, 1 + n + i, 1 + n + j
        if i == n - 1: continue      # leave the notch open
        f += [(0, I, J), (I, Oi, Oj), (I, Oj, J)]
        meta += [(0.1, 0.0, rng.random()), (0.6, 1.0, rng.random()), (0.5, 0.6, rng.random())]
    return np.array(v, np.float32), f, np.array(meta, np.float32)

LEAF_G = leaf_geom()
MAPLE_G = maple_geom()

def place(v, base, dirv, nrm, scale=1.0):
    x, y, z = frame3(dirv, nrm)
    return (np.asarray(base, np.float32) + scale * (v[:, :1] * x + v[:, 1:2] * y + v[:, 2:3] * z)).astype(np.float32)

def leaf_obj(geom, colors, base=(0, 0, 0), dirv=(0, 1, 0), nrm=(0, 0, 1), scale=1.0, casts=True, pos=None, rot=None):
    v, f, meta = geom
    vv = place(v, base, dirv, nrm, scale) if pos is None else v * scale
    m, _ = two_sided(vv, f, colors, meta)
    if pos is None: return obj(m, casts=casts)
    return obj(m, pos, rot, 1.0, casts)

def fade_colors(meta, k, src, dst, order='edge', soft=0.18):
    """Per-face colour change src->dst as k goes 0..1. order: 'edge' (edges first) or 'center'."""
    out = []
    for i, (u, e, r) in enumerate(meta):
        th = (0.55 * (1 - e) + 0.45 * r) if order == 'edge' else (0.6 * e + 0.4 * r)
        w = clamp((k * (1 + soft) - th * 1.0) / soft)
        a = src[i] if isinstance(src, list) else src
        b = dst[i] if isinstance(dst, list) else dst
        out.append(mixc(a, b, w))
    return out

def green_list(meta, seed=0):
    rng = random.Random(seed); return [GREEN[rng.randrange(3)] for _ in meta]

def autumn_list(meta, seed=0, reds=False):
    rng = random.Random(seed); out = []
    for u, e, r in meta:
        if reds: out.append(CRIMSON if rng.random() < 0.3 else RED)
        else: out.append(ORANGE if (e > 0.6 and rng.random() < 0.55) else (GOLD if rng.random() < 0.3 else YELLOW))
    return out


# ---------- trees + background ----------
AUT = [hexc('#ffc23a'), hexc('#ff8a26'), hexc('#e0452a'), hexc('#f2a531'), hexc('#c9302c')]

def deci_parts(seed, s=1.0):
    """Round low-poly broadleaf tree: (trunk mesh, canopy mesh, canopy face thresholds)."""
    rng = random.Random(seed)
    trunk = xform(radial(lathe([(0.13, 0), (0.1, 0.55), (0.07, 0.95)], 7, BARK)), scale=s)
    blobs = []
    for i in range(4):
        a = i * 2.1 + rng.uniform(-0.3, 0.3); rr = 0.3 if i < 3 else 0.42
        c = (0.28 * math.cos(a) if i < 3 else 0, 1.05 + rng.uniform(-0.05, 0.12) + (0.18 if i == 3 else 0), 0.28 * math.sin(a) if i < 3 else 0)
        blobs.append(xform(rock((0, 0, 0), seed * 7 + i, rr, 1, 0.12), c))
    can = xform(merge(*blobs), scale=s)
    th = np.array([rng.random() for _ in range(len(can.f))])
    return trunk, can, th

def canopy_colors(can, th, k, target, seed):
    rng = random.Random(seed); n = len(can.f)
    base = np.array([GREEN[rng.randrange(3)] for _ in range(n)], np.float32)
    tgt = np.array([AUT[(target + (1 if rng.random() < 0.25 else 0)) % len(AUT)] for _ in range(n)], np.float32)
    w = np.clip((k * 1.2 - th) / 0.2, 0, 1)[:, None]
    return base * (1 - w) + tgt * w

BG_TREES = []
_r = random.Random(5)
for i in range(26):
    x = _r.uniform(-34, 34); z = _r.uniform(-48, -18)
    BG_TREES.append((deci_parts(100 + i, _r.uniform(2.4, 3.6)), (x, z), i % 5))
BG_HILLS = [obj(far_island(60 + i, s, '#7fae6a'), (x, -4.2, z), (0, i, 0), casts=False)
            for i, (x, z, s) in enumerate([(-30, -70, 6.0), (12, -78, 7.5), (40, -64, 5.0), (-55, -60, 4.5)])]
BG_GROUND = grid(24, 18, 160, 84, lambda x, z: -4.0 + 0.35 * math.sin(x * 0.12) * math.cos(z * 0.09),
                 lambda p: hexc('#8cc56a') if (int(p[0] * 0.3 + p[2] * 0.2) % 2) else hexc('#7db95e'), seed=3)

def sky(top, mid, bot):
    return gradient([(0, top), (0.55, mid), (1, bot)])

def backdrop(fr, cam, k, t, ground_y=-4.0, ground=True):
    """Distant autumn valley: rolling ground, hills, broadleaf trees turning colour by k."""
    objs = ([obj(BG_GROUND, (0, ground_y + 4.0, -38), casts=False)] if ground else []) + BG_HILLS
    for (trunk, can, th), (x, z), tgt in BG_TREES:
        m = Mesh(can.v, can.f, canopy_colors(can, th, k, tgt, int(x * 10)))
        objs += [obj(trunk, (x, ground_y, z), casts=False), obj(m, (x, ground_y, z), casts=False)]
    return objs


# ---------- s0: autumn valley with a big hero tree ----------
def hero_tree():
    rng = random.Random(42)
    parts = [radial(lathe([(0.42, 0), (0.3, 0.6), (0.24, 1.5), (0.18, 2.1)], 9, BARK, 3, 0.02))]
    tips = [(-1.05, 2.75, 0.15), (1.1, 2.85, -0.1), (0.1, 3.4, 0.25), (-0.35, 2.6, -0.8), (0.55, 2.5, 0.75)]
    for p in tips: parts.append(rod(BARK2, (0, 1.75, 0), p, 0.14, 0.07))
    trunk = merge(*parts)
    blobs, cols = [], []
    centres = [(-1.15, 3.0, 0.15, 0.85), (1.2, 3.1, -0.1, 0.85), (0.1, 3.75, 0.2, 0.95), (-0.4, 2.85, -0.85, 0.75),
               (0.6, 2.75, 0.8, 0.75), (-0.5, 3.55, -0.3, 0.7), (0.75, 3.55, -0.35, 0.7), (0.0, 3.0, 0.0, 0.9)]
    for i, (x, y, z, r) in enumerate(centres):
        b = xform(rock((0, 0, 0), 300 + i, r, 1, 0.1), (x, y, z)); blobs.append(b)
    pal = [AUT[0], AUT[1], AUT[2], AUT[3], AUT[1], AUT[4], AUT[0], AUT[3]]
    for b, c in zip(blobs, pal):
        b.c = np.array([tuple(ch * rng.uniform(0.93, 1.05) for ch in c) for _ in range(len(b.f))], np.float32)
    can = merge(*blobs)
    return trunk, can
HERO_TRUNK, HERO_CAN = hero_tree()
S0_GROUND = grid(26, 26, 60, 60, lambda x, z: 0.25 * math.sin(x * 0.25) * math.cos(z * 0.2) * min(1, math.hypot(x, z) / 6),
                 lambda p: hexc('#97ca6c') if p[1] < 0.05 else hexc('#9ccd70'), seed=8)
S0_TREES = []
_r = random.Random(9)
for i, (x, z) in enumerate([(-5.5, -4), (5.2, -5), (-8, -10), (8.5, -9), (-3.2, -11), (3.6, -13), (-11, -6), (11.5, -4.5), (0.5, -17), (-7, -17), (7.5, -16)]):
    S0_TREES.append((deci_parts(200 + i, _r.uniform(1.3, 1.9)), (x, z), i % 5))
S0_CLOUDS = [(cloud(90 + i, s), x, y, z) for i, (x, y, z, s) in enumerate([(-8, 9.5, -22, 1.6), (-17, 12.5, -30, 2.3)])]
FALL0 = [(random.Random(i).uniform(-2.2, 2.2), random.Random(i + 50).uniform(0, 5), random.Random(i + 90).uniform(1.7, 2.3), i) for i in range(14)]
SMALL_LEAF = leaf_geom(0.42, 0.16, 5, 0.03, 0.05)

def falling_leaf(x0, z0, t0, i, t, ground=0.02, top=2.9):
    """A small leaf drifting down from the canopy; lands flat and stays."""
    d = t - t0
    if d < 0: return None
    y = top - 0.75 * d
    col = [AUT[[0, 1, 2, 3][i % 4]]] * len(SMALL_LEAF[1])
    if y <= ground + 0.03:
        dl = (top - ground - 0.03) / 0.75
        x = x0 + 0.35 * math.sin(dl * 2.1 + i); return leaf_obj(SMALL_LEAF, col, pos=(x, ground + 0.03, z0), rot=(-math.pi / 2, i, 0))
    x = x0 + 0.35 * math.sin(d * 2.1 + i)
    rk = clamp((y - ground) / 1.2)
    return leaf_obj(SMALL_LEAF, col, pos=(x, y, z0), rot=(lerp(-math.pi / 2, -1.0 + 0.4 * math.sin(d * 3 + i), rk), d * 1.3 + i, 0.5 * math.sin(d * 2.4 + i) * rk), casts=True)

def s0(t):
    fr = sky('#5bb8ef', '#bfe4f7', '#fff1dc'); k = ease(t / 3.2)
    add_glow(fr, 830, 330, 160, (255, 230, 180), 0.55); cv2.circle(fr, (830, 330), 68, (255, 246, 222), -1, L)
    cam = Cam((lerp(1.2, 0.8, k), lerp(3.0, 2.8, k), lerp(12.5, 10.5, k)), (0, 1.55, 0), fov=50)
    objs = [obj(S0_GROUND, casts=False), obj(HERO_TRUNK), obj(HERO_CAN)]
    for (trunk, can, th), (x, z), tgt in S0_TREES:
        m = Mesh(can.v, can.f, canopy_colors(can, th, 1.0, tgt, int(x * 10)))
        objs += [obj(trunk, (x, 0, z), casts=False), obj(m, (x, 0, z), casts=False)]
    objs += [obj(c, (x + t * 0.3, y, z), casts=False) for c, x, y, z in S0_CLOUDS]
    for x0, t0, z0, i in FALL0:
        o = falling_leaf(x0, z0, t0 - 4.0, i, t)
        if o: objs.append(o)
    render(fr, cam, objs, fog=((255, 241, 220), 18, 60))
    header(fr, ST['label'])
    pop(fr, text_layer('Why do leaves change', 70, (255, 255, 255), FB, stroke=8, scol=(60, 30, 10), maxw=1040), 540, 1330, t, -0.3, 0.3)
    pop(fr, text_layer('COLOR?', 170, ORANGE, FB, stroke=12, scol=(90, 30, 10)), 540, 1515, t, 0.8, 0.45)
    return fr


# ---------- s1, s2: a branch of leaves against the valley ----------
BR_CAM = Cam((0, 0.2, 8.0), (0, 0.0, 0), fov=50)
BRANCH = merge(rod(BARK, (-3.2, 1.55, -0.2), (-0.6, 1.05, 0), 0.13, 0.09),
               rod(BARK, (-0.66, 1.053, -0.003), (1.55, 0.95, 0.1), 0.09, 0.05),
               rod(BARK2, (-1.2, 1.17, -0.05), (-0.45, 2.0, -0.1), 0.06, 0.03),
               xform(icosphere(BARK, 2, 0.079), (-0.6, 1.05, 0)), xform(icosphere(BARK, 2, 0.062), (-1.2, 1.17, -0.05)))
# (attach point on branch, leaf direction, normal, scale)
BR_LEAVES = [((-1.85, 1.31, -0.08), (-0.35, -1, 0.15), (0.1, 0.1, 1), 1.15),
             ((-0.95, 1.12, -0.02), (0.15, -1, 0.25), (-0.15, 0.1, 1), 1.3),
             ((0.05, 1.02, 0.03), (-0.2, -1, 0.2), (0.2, 0.05, 1), 1.25),
             ((0.95, 0.98, 0.07), (0.35, -1, 0.15), (-0.1, 0.1, 1), 1.1),
             ((1.45, 0.95, 0.09), (0.9, 0.35, 0.1), (0, 0.2, 1), 0.8),
             ((-0.45, 2.0, -0.1), (0.6, 1, 0.2), (0.1, -0.1, 1), 0.65)]
PET = 0.2

def branch_leaves(k, dst='olive'):
    objs, blades = [], []
    for i, (p, d, n, s) in enumerate(BR_LEAVES):
        dh = unit(d); b = np.array(p, np.float32) + dh * PET
        objs.append(obj(rod(hexc('#6f8f3a'), np.array(p) - dh * 0.03, b + dh * 0.04, 0.022, 0.018, 5)))
        g = green_list(LEAF_G[2], i)
        tgt = OLIVE if dst == 'olive' else autumn_list(LEAF_G[2], i)
        objs.append(leaf_obj(LEAF_G, fade_colors(LEAF_G[2], k, g, tgt), b, dh, n, s))
        blades.append((b, dh, s))
    return objs, blades

def sky_k(k):
    top = lerpc(hexc('#5bb8ef'), hexc('#6a7fd0'), k); mid = lerpc(hexc('#bfe4f7'), hexc('#ffc79a'), k); bot = lerpc(hexc('#fff1dc'), hexc('#ffb27a'), k)
    return gradient([(0, '#%02x%02x%02x' % top), (0.55, '#%02x%02x%02x' % mid), (1, '#%02x%02x%02x' % bot)]), mid

def branch_shot(fr_k, leaf_k, t, sun, tree_k, dst='olive'):
    fr, hz = sky_k(fr_k)
    add_glow(fr, sun[0], sun[1], 150, lerpc((255, 236, 190), (255, 170, 90), fr_k), 0.55)
    cv2.circle(fr, (int(sun[0]), int(sun[1])), 62, lerpc((255, 248, 225), (255, 200, 130), fr_k), -1, L)
    leaves, blades = branch_leaves(leaf_k, dst)
    objs = backdrop(fr, BR_CAM, tree_k, t) + [obj(BRANCH)] + leaves
    render(fr, BR_CAM, objs, fog=(hz, 20, 80))
    return blades

def _s1(t, TM):
    fr, hz = sky_k(0)
    add_glow(fr, 850, 330, 150, (255, 236, 190), 0.55); cv2.circle(fr, (850, 330), 62, (255, 248, 225), -1, L)
    leaves, blades = branch_leaves(0)
    render(fr, BR_CAM, backdrop(fr, BR_CAM, 0, t) + [obj(BRANCH)] + leaves, fog=(hz, 20, 80))
    t2 = TM['caps'][1][1]
    # sunlight streaming into the leaves (second caption)
    if t > t2 - 0.3:
        a = clamp((t - t2 + 0.3) / 0.4)
        for j, (b, dh, s) in enumerate(blades[:4]):
            tgt = proj(BR_CAM, b + dh * 0.5 * s)
            for q in range(5):
                u = ((t - t2) * 0.9 + q / 5) % 1.0
                x = lerp(850, tgt[0], u); y = lerp(330, tgt[1], u)
                add_glow(fr, x, y, 12, (255, 230, 140), 0.45 * a)
                cv2.circle(fr, (int(x), int(y)), 5, (255, 246, 200), -1, L)
        # sugar flowing from each leaf back into the branch
        for j, (b, dh, s) in enumerate(blades[:4]):
            for q in range(3):
                u = ((t - t2) * 0.7 + q / 3 + j * 0.2) % 1.0
                p = b + dh * (0.7 * s * (1 - u)) - dh * PET * clamp(u * 1.3 - 0.3)
                pp = proj(BR_CAM, p + np.array([0, 0, 0.08]))
                add_glow(fr, pp[0], pp[1], 16, (255, 200, 60), 0.8 * a)
                cv2.circle(fr, (int(pp[0]), int(pp[1])), 7, (255, 214, 80), -1, L)
                cv2.circle(fr, (int(pp[0]), int(pp[1])), 7, (120, 80, 10), 2, L)
    b, dh, s = blades[1]
    callout(fr, 'chlorophyll', (205, 255, 190), proj(BR_CAM, b + dh * 0.6 * s), 300, 1210, clamp((t - 0.6) / 0.3))
    header(fr, ST['label']); kinetic_captions(fr, t, TM); return fr

def s2(t, TM):
    D = TM['dur']; ks = ease(t / (D * 0.8))
    fr, hz = sky_k(ks)
    sun = (lerp(850, 880, ks), lerp(330, 760, ks))
    add_glow(fr, sun[0], sun[1], 150, lerpc((255, 236, 190), (255, 160, 80), ks), 0.6)
    cv2.circle(fr, (int(sun[0]), int(sun[1])), 62, lerpc((255, 248, 225), (255, 196, 120), ks), -1, L)
    t2 = TM['caps'][1][1]
    kl = ease((t - t2) / 2.8)
    leaves, blades = branch_leaves(kl)
    render(fr, BR_CAM, backdrop(fr, BR_CAM, 0.75 * ks, t) + [obj(BRANCH)] + leaves, fog=(hz, 20, 80))
    a1 = clamp((t - 0.4) / 0.3); a2 = clamp((t - 1.3) / 0.3)
    if a1 > 0: pop(fr, text_layer('shorter days', 54, (255, 240, 200), FB, stroke=6, scol=(60, 30, 20)), 300, 1180, t, 0.4)
    if a2 > 0: pop(fr, text_layer('cooler nights', 54, (200, 225, 255), FB, stroke=6, scol=(20, 30, 70)), 300, 1260, t, 1.3)
    header(fr, ST['label']); kinetic_captions(fr, t, TM); return fr


# ---------- s3: one leaf, close up: the hidden yellow and orange ----------
S3_CAM = Cam((0.85, 0.75, 5.6), (0.35, 0.65, 0), fov=50)
S3_TWIG = rod(BARK, (-2.9, 2.45, -0.3), (0.6, 1.85, 0), 0.11, 0.025)
S3_P = np.array((-0.15, 1.979, -0.064), np.float32)
S3_D = unit((0.12, -1, 0.12)); S3_N = (0.15, 0.1, 1); S3_S = 2.15

def s3(t, TM):
    fr, hz = sky_k(0.55)
    add_glow(fr, 900, 760, 150, (255, 170, 90), 0.5)
    k = ease((t - 0.5) / 2.6)
    g = green_list(LEAF_G[2], 3); tgt = autumn_list(LEAF_G[2], 3)
    b = S3_P + S3_D * 0.32
    objs = backdrop(fr, S3_CAM, 0.55, t, -5.0) + [obj(S3_TWIG), obj(rod(hexc('#7a8a3a'), S3_P + S3_D * 0.012, b + S3_D * 0.05, 0.026, 0.022, 6)),
                                                 leaf_obj(LEAF_G, fade_colors(LEAF_G[2], k, g, tgt), b, S3_D, S3_N, S3_S)]
    render(fr, S3_CAM, objs, fog=(hz, 20, 80))
    # sparkles where the colour shows through
    rng = random.Random(1)
    for i in range(9):
        ph = rng.random(); u = rng.uniform(0.2, 0.85); sd = rng.uniform(-0.6, 0.6)
        x, y, z = frame3(S3_D, S3_N)
        hw = 0.36 * math.sin(math.pi * u) ** 0.75 * (1 - 0.25 * u)
        p = b + S3_S * (u * S3_D + sd * hw * x) + z * 0.12
        a = k * max(0, math.sin((t * 1.6 + ph) * math.pi)) ** 3
        if a > 0.02:
            pp = proj(S3_CAM, p); add_glow(fr, pp[0], pp[1], 18, (255, 245, 200), 0.45 * a)
    tip = proj(S3_CAM, b + S3_D * S3_S * 0.32 + frame3(S3_D, S3_N)[0] * 0.42)
    callout(fr, 'yellow & orange', YELLOW, tip, 850, 640, clamp((t - 2.3) / 0.3))
    header(fr, ST['label']); kinetic_captions(fr, t, TM); return fr


# ---------- s4: maple leaf turning red ----------
S4_CAM = Cam((-0.5, -0.1, 5.8), (0.0, 0.75, 0), fov=50)
S4_TWIG = merge(rod(BARK, (3.0, 2.75, -0.4), (-0.4, 2.3, 0), 0.11, 0.025))
S4_P = np.array((0.25, 2.386, -0.076), np.float32)
S4_D = unit((-0.08, -1, 0.15)); S4_N = (-0.1, 0.05, 1)

MS = 2.6
def s4(t, TM):
    fr = sky('#4a6fc4', '#ffb88a', '#ff9a6a')
    add_glow(fr, 200, 820, 160, (255, 160, 90), 0.5)
    tb = TM['caps'][1][1]
    k = ease((t - 0.8) / (tb - 0.8))
    yel = autumn_list(MAPLE_G[2], 4); red = autumn_list(MAPLE_G[2], 4, True)
    b = S4_P + S4_D * 0.62
    cols = fade_colors(MAPLE_G[2], k, yel, red, 'center')
    # the maple blade grows from the notch along -S4_D... notch at b, blade points down
    objs = backdrop(fr, S4_CAM, 1.0, t, -5.0) + [obj(S4_TWIG), obj(rod(hexc('#9a3a2a'), S4_P + S4_D * 0.012, b + S4_D * 0.02, 0.022, 0.02, 6)),
                                                leaf_obj(MAPLE_G, cols, b, S4_D, S4_N, MS)]
    render(fr, S4_CAM, objs, fog=((255, 184, 138), 20, 80))
    # sugar specks inside the leaf turn red
    x, y, z = frame3(S4_D, S4_N); rng = random.Random(2)
    for i in range(16):
        ang = rng.uniform(-150, 150); rr = rng.uniform(0.05, 0.5) * MS * 0.62 * (0.7 if abs(ang) > 100 else 1.0)
        p = b + S4_D * (0.12 * MS + rr * math.cos(math.radians(ang))) + x * rr * math.sin(math.radians(ang)) + z * 0.2
        pp = proj(S4_CAM, p); red_w = clamp((k * 1.3 - rr / (MS * 0.62)) / 0.3)
        a = clamp((t - 0.4) / 0.4) * (0.75 + 0.25 * math.sin(t * 6 + i))
        if t > tb: a *= 1.0 + 0.4 * math.sin((t - tb) * 10)
        c = lerpc((255, 226, 120), (255, 80, 90), red_w)
        add_glow(fr, pp[0], pp[1], 20, c, 0.7 * a)
        cv2.circle(fr, (int(pp[0]), int(pp[1])), 7, lerpc((255, 240, 170), (255, 120, 120), red_w), -1, L)
    tip = proj(S4_CAM, b + S4_D * MS * 0.32 - x * 0.3 + z * 0.2)
    if t > tb:
        callout(fr, 'sugar', (255, 226, 120), tip, 200, 1230, clamp((t - tb) / 0.3))
    header(fr, ST['label']); kinetic_captions(fr, t, TM); return fr



# ---------- s5: the leaf lets go ----------
S5_CAM = Cam((0.2, 0.9, 8.6), (0.2, 0.55, 0), fov=50)
GY = -0.7
MEADOW = grid(40, 40, 64, 46, lambda x, z: GY, lambda p: hexc('#9ccc6e') if (int(p[0] * 0.7) + int(p[2] * 0.9)) % 2 else hexc('#93c566'), seed=12)
def _trunk_profile():
    pts = [(0.5, 0), (0.36, 0.7)]
    y = 0.7
    while y < 8.5:
        y = min(8.5, y + 0.4); r = 0.36 - 0.06 * min(1, (y - 0.7) / 2.3) - 0.04 * max(0, (y - 3.0) / 5.5); pts.append((r, y))
    return pts
S5_TRUNK = radial(lathe(_trunk_profile(), 9, BARK, 5, 0.01))
S5_TRUNK_POS = (-2.05, GY - 0.05, -0.7)
S5_BRANCH = merge(rod(BARK, (-2.0, 2.15, -0.65), (0.0, 2.6, -0.2), 0.14, 0.09),
                  rod(BARK, (-0.06, 2.587, -0.21), (1.9, 2.75, 0.05), 0.09, 0.05),
                  rod(BARK2, (0.6, 2.64, -0.12), (1.15, 2.42, 0.18), 0.05, 0.035),
                  xform(icosphere(BARK, 2, 0.079), (0.0, 2.6, -0.2)),
                  xform(rock(BARK, 77, 1.0, 2, 0.06), (-1.86, 2.18, -0.63), (0, 0, 0.22), (0.22, 0.2, 0.2)), xform(icosphere(BARK2, 2, 0.05), (0.6, 2.64, -0.12)),
                  xform(icosphere(BARK2, 1, 0.038), (1.15, 2.42, 0.18)))
HERO_P = np.array((1.15, 2.42, 0.18), np.float32)       # end of the little twig = where the leaf stem joins
HANG = [((-1.2, 2.35, -0.44), (0.05, -1, 0.2), 1.0, 0), ((-0.7, 2.46, -0.33), (0.2, -1, 0.25), 1.05, 1),
        ((-0.1, 2.58, -0.21), (-0.1, -1, 0.3), 0.95, 2)]
PILE = [(-0.9, 1.6, 0.2, 0), (-0.4, 2.6, -2.4, 1), (-0.9, 0.2, -1.7, 2), (2.2, 0.4, 1.2, 3), (2.0, 3.2, -2.2, 4), (-0.1, 2.3, 1.1, 0)]

def hero_leaf_mesh():
    v, f, meta = leaf_geom(1.0, 0.36, 7, 0.018, 0.025)
    vv = v * 1.25 + np.array([0, 0.18, 0], np.float32)
    cols = autumn_list(meta, 11)
    blade, _ = two_sided(vv, f, cols, meta)
    pet = rod(hexc('#8a4a22'), (0, -0.02, 0), (0, 0.2, 0), 0.026, 0.022, 5)
    return merge(pet, blade)
HERO_LEAF = hero_leaf_mesh()
HANG_ROT = (-0.25, 0.0, math.pi - 0.3)

def s5(t, TM):
    fr = sky('#5a8fe0', '#ffd2a0', '#ffe8c8')
    add_glow(fr, 360, 540, 150, (255, 200, 130), 0.5); cv2.circle(fr, (360, 540), 60, (255, 236, 200), -1, L)
    tr = TM['caps'][1][1] + 0.15
    objs = backdrop(fr, S5_CAM, 1.0, t, GY, ground=False) + [obj(MEADOW, casts=False), obj(S5_TRUNK, S5_TRUNK_POS), obj(S5_BRANCH)]
    for p, d, s_, i in HANG:
        dh = unit(d); b = np.array(p, np.float32) + dh * 0.18
        objs.append(obj(rod(hexc('#8a4a22'), np.array(p) - dh * 0.03, b + dh * 0.03, 0.022, 0.018, 5)))
        objs.append(leaf_obj(LEAF_G, autumn_list(LEAF_G[2], 20 + i, i == 1), b, dh, (0, 0.1, 1), s_))
    for x, a, z, i in PILE:
        objs.append(obj(two_sided(SMALL_LEAF[0] * np.array([2.2, 2.2, 0.35], np.float32), SMALL_LEAF[1], [AUT[i]] * len(SMALL_LEAF[1]), SMALL_LEAF[2])[0], (x, GY + 0.02, z), (-math.pi / 2, a, 0), 1.0, False))
    # corky layer: a dark ring where the stem meets the twig (stays as the leaf scar)
    ka = ease((t - 0.7) / 0.35)
    if ka > 0:
        objs.append(obj(rod(hexc('#3a2414'), (0, 0, 0), (0, 0.1, 0), 0.062, 0.062, 8), HERO_P, (HANG_ROT[0], 0, HANG_ROT[2]), ka))
    # the hero leaf
    if t < tr:
        wig = 0.06 * math.sin(t * 13) * clamp((t - 1.6) / 0.6)
        objs.append(obj(HERO_LEAF, HERO_P, (HANG_ROT[0], 0, HANG_ROT[2] + wig), 1.0))
        pos = HERO_P
    else:
        tau = t - tr; f = clamp(tau / 2.1); fy = 0.45 * f + 0.55 * f * f * (3 - 2 * f)
        land = np.array((0.6, GY + 0.04, -1.15), np.float32)
        sway = -0.3 * math.sin(2.5 * tau) * (1 - f) * ease(tau / 0.5)
        pos = HERO_P * (1 - fy) + land * fy + np.array((sway, 0, 0), np.float32)
        # stay in front of the hanging leaves until below them, then drift back to the landing spot
        pos[2] = lerp(HERO_P[2] + 0.35 * ease(tau / 0.5), land[2], ease((fy - 0.5) / 0.5))
        e1 = ease(tau / 0.8); fl = clamp((f - 0.7) / 0.3)
        rx = lerp(lerp(HANG_ROT[0], -1.2, e1) + 0.35 * math.sin(3.2 * tau) * (1 - f), -math.pi / 2, fl)
        rz = HANG_ROT[2] + 0.4 * math.sin(2.5 * tau) * (1 - f) * e1
        objs.append(obj(HERO_LEAF, tuple(pos), (rx, 0.35 * min(tau, 2.1), rz), 1.0))
    render(fr, S5_CAM, objs, fog=((255, 222, 190), 20, 80))
    ring = proj(S5_CAM, HERO_P + np.array((0.03, -0.04, 0.06), np.float32))
    ca = clamp((t - 0.9) / 0.3) * clamp((tr - 0.05 - t) / 0.3)
    if ca > 0:
        rr = int(40 + 6 * math.sin(t * 7)); ov = fr.copy()
        cv2.circle(ov, (int(ring[0]), int(ring[1])), rr, (255, 225, 160), 5, L); cv2.addWeighted(ov, ca, fr, 1 - ca, 0, fr)
        callout(fr, 'corky layer', (255, 225, 160), (ring[0] + rr * 0.5, ring[1] - rr * 0.85), 860, 320, ca)
    header(fr, ST['label']); kinetic_captions(fr, t, TM); return fr


# ---------- s6: end card ----------
STAR = star4(hexc('#ffc25a'), 1.0, 0.35)
END_LEAVES = [((1 if i % 2 else -1) * random.Random(i).uniform(1.55, 2.2), random.Random(i + 7).uniform(0, 1), i) for i in range(9)]
def s6(t):
    fr = gradient([(0, '#3a1430'), (1, '#8a3a2a')]); motes(fr, t, 6, 40, (255, 200, 120), True, (2, 6))
    cam = Cam((0, 0, 6), (0, 0, 0))
    objs = [obj(STAR, (0, 1.05, 0), (0.25, t * 2.2, 0), 0.85 * bounce(t / 0.6), False)]
    for x, ph, i in END_LEAVES:
        y = 4.2 - ((t * 0.55 + ph * 8.4) % 8.4)
        if abs(x) < 1.3 and -0.6 < y < 2.6: continue        # keep the star and words clear
        objs.append(obj(two_sided(SMALL_LEAF[0] * 1.6, SMALL_LEAF[1], [AUT[i % 5]] * len(SMALL_LEAF[1]), SMALL_LEAF[2])[0],
                        (x, y, -0.5), (0.4 * math.sin(t * 2 + i), t * 0.8 + i, 0.6 * math.sin(t * 1.7 + i)), 1.0, False))
    render(fr, cam, objs, ambient=0.7, diffuse=0.45, shadows=False)
    pop(fr, text_layer('Follow', 70, (255, 255, 255), FB), 540, 920, t, 0.2)
    pop(fr, text_layer('WHYZZLE', 160, (255, 200, 110), FB, stroke=8, scol=(50, 15, 30)), 540, 1060, t, 0.4)
    pop(fr, text_layer('for something new every day!', 56, (255, 225, 210), FM), 540, 1190, t, 0.7)
    return fr

def build(TM):
    return [s0, lambda t: _s1(t, TM[1]), lambda t: s2(t, TM[2]), lambda t: s3(t, TM[3]),
            lambda t: s4(t, TM[4]), lambda t: s5(t, TM[5]), s6]
