import math, random, numpy as np, cv2
from lib import *
from lib3d import *
from lib3d import _apply

MOOD = 'upbeat'; MUSIC_VOL = 0.2
SAME_VIEW = set()
SFX = [(2, 0, 'whoosh'), (4, 2, 'pop'), (5, 0, 'pop')]
SFX_VOL = 0.45
ST = SERIES['nature']

# hand-picked caption word groups (natural phrases)
import lib as _lib
_GROUPS = {
    "Snow is made of tiny ice crystals…": ["Snow is made of", "tiny ice crystals"],
    "…but a chunk of ice is see-through, like glass!": ["but a chunk of ice", "is see-through,", "like glass!"],
    "So let's zoom in on a snowflake!": ["So let's zoom in", "on a snowflake!"],
    "It's covered in flat faces and sharp edges, like a tiny gem!": ["It's covered", "in flat faces", "and sharp edges,", "like a tiny gem!"],
    "When sunlight hits snow, it bounces off crystal after crystal…": ["When sunlight", "hits snow,", "it bounces off", "crystal", "after crystal"],
    "…zig-zagging every which way, and right back out!": ["zig-zagging", "every which way,", "and right back out!"],
    "Sunlight is a mix of every color…": ["Sunlight is a mix", "of every color"],
    "…and snow bounces them all back, together!": ["and snow bounces", "them all back,", "together!"],
    "And all the colors mixed up look… white!": ["And all the colors", "mixed up look", "white!"],
    "Here's the fun part: poke a deep hole in snow, and it looks blue inside!": ["Here's the fun part:", "poke a deep hole", "in snow,", "and it looks", "blue inside!"],
    "Ice soaks up a little red light, so deep down, more blue is left!": ["Ice soaks up", "a little red light,", "so deep down,", "more blue is left!"],
}
_auto = _lib._groups
def _groups(text, *a, **k):
    g = _GROUPS.get(text)
    if g:
        assert ' '.join(g) == text.replace('…', ' ').strip().replace('  ', ' '), text
        return [x.split() for x in g]
    return _auto(text, *a, **k)
_lib._groups = _groups


def smooth(x):
    x = clamp(x); return x * x * (3 - 2 * x)

SNOWS = [(238, 244, 255), (232, 240, 252), (244, 248, 255), (228, 236, 250)]
ICY = [(205, 230, 255), (225, 242, 255), (188, 218, 250), (240, 250, 255), (214, 236, 255)]


# ---------- snowy world kit ----------
def snow_ground(seed=1, h=None, n=60, size=120):
    rng = random.Random(seed)
    if h is None:
        h = lambda x, z: 0.28 * math.sin(x * 0.17 + 1.3) * math.cos(z * 0.13) + 0.08 * math.sin(x * 0.6 + z * 0.4)
    def col(p):
        rng.seed(int((p[0] + 200) * 5) * 997 + int((p[2] + 200) * 5))
        return SNOWS[rng.randrange(len(SNOWS))]
    return grid(n, n, size, size, h, col, seed), h

def pine(seed=0, s=1.0):
    rng = random.Random(seed)
    g = hexc(rng.choice(['#2f7d4f', '#2a6e48', '#38895a']))
    parts = [cylinder(hexc('#6e4528'), 0.1, 0.55, 6)]
    for k in range(3):
        y0 = 0.4 + k * 0.5; hh = 0.95 - k * 0.1; r = 0.78 - k * 0.19
        tier = lathe([(r, y0), (r * 0.52, y0 + hh * 0.48), (0.001, y0 + hh)], 8, g, seed * 10 + k, 0.03)
        tier.paint(lambda p, y0=y0, hh=hh: rng.choice(SNOWS) if p[1] > y0 + hh * 0.5 else g)
        parts.append(tier)
    return xform(merge(*parts), scale=s)

def snowman():
    W_ = (242, 246, 255)
    parts = [xform(icosphere(W_, 1, 0.55).jitter(0.02, 1), (0, 0.48, 0)),
             xform(icosphere(W_, 1, 0.4).jitter(0.015, 2), (0, 1.15, 0)),
             xform(icosphere(W_, 1, 0.3).jitter(0.01, 3), (0, 1.66, 0))]
    coal = hexc('#22252c')
    for dx in (-0.1, 0.1):
        d = np.array([dx, 0.07, 0.27]); d = d / np.linalg.norm(d) * 0.285
        parts.append(xform(icosphere(coal, 0, 0.04), (d[0], 1.66 + d[1], d[2])))
    for k, yy in enumerate((1.02, 1.18, 1.34)):
        zz = math.sqrt(max(0.0, 0.4 ** 2 - (yy - 1.15) ** 2)) - 0.01
        parts.append(xform(icosphere(coal, 0, 0.045), (0, yy, zz)))
    parts.append(xform(cone(hexc('#ff8a2a'), 0.055, 0.3, 6), (0, 1.64, 0.25), (math.pi / 2, 0, 0)))   # nose sticks out of the face
    parts.append(xform(cylinder(coal, 0.3, 0.04, 10), (0, 1.88, 0)))            # brim rests on the head
    parts.append(xform(cylinder(coal, 0.19, 0.3, 10), (0, 1.9, 0)))
    parts.append(xform(cylinder(hexc('#d33a3a'), 0.195, 0.06, 10), (0, 1.93, 0)))
    for sg in (-1, 1):                                                            # twig arms start inside the body
        parts.append(xform(box(hexc('#6e4528'), 0.62, 0.05, 0.05), (sg * 0.58, 1.27, 0), (0, 0, sg * 0.45)))
    return merge(*parts)
SNOWMAN = snowman()

def mountain(seed, s):
    m = lathe([(2.6, -0.3), (1.8, 0.7), (0.9, 1.6), (0.15, 2.3)], 9, (0, 0, 0), seed, 0.12)
    m.paint(lambda p: (236, 242, 252) if p[1] > 0.9 else (170, 190, 215))
    return xform(m, scale=s)

WSKY = [(0, '#5e9ee0'), (0.55, '#a9d2f3'), (1, '#e6f3ff')]
HAZE = (226, 238, 250)


# ---------- s0: snowy valley ----------
G0, H0 = snow_ground(1)
_r0 = random.Random(5)
PINES0 = []
for i, (x, z, s) in enumerate([(-3.2, -2.5, 1.3), (-4.6, -5.5, 1.6), (3.6, -3.8, 1.5), (5.2, -7.5, 1.8), (-1.6, -8.5, 1.4),
                               (1.5, -11, 1.7), (-6.5, -11, 2.0), (7.5, -13, 2.1), (-9, -6, 1.7), (9.5, -5, 1.6), (-3.5, -15, 2.2)]):
    PINES0.append(obj(pine(i, s), (x, H0(x, z) - 0.05, z), (0, _r0.uniform(0, 6), 0)))
MOUNTS = [obj(mountain(40 + i, s), (x, -0.4, z), (0, i, 0), casts=False)
          for i, (x, z, s) in enumerate([(-18, -40, 3.2), (6, -48, 4.2), (24, -38, 3.0), (-34, -30, 2.6)])]
SM0 = (1.25, 0.0, -1.4)

def s0(t):
    fr = sun_sky(WSKY[0][1], WSKY[1][1], WSKY[2][1], sun=(820, 360), sun_col=(255, 240, 210))
    cam = Cam((0, 2.3, lerp(8.6, 7.8, ease(t / 3.2))), (0, 1.4, -2))
    sm = obj(SNOWMAN, (SM0[0], H0(SM0[0], SM0[2]) - 0.06, SM0[2]), (0, -0.35, 0), 0.9 * (0.8 + 0.2 * bounce(t / 0.6)))
    render(fr, cam, [obj(G0, casts=False)] + PINES0 + MOUNTS + [sm], fog=(HAZE, 12, 55), shadow_strength=0.45)
    motes(fr, t, 3, 70, (255, 255, 255), False, (3, 7))
    header(fr, ST['label'], clamp(t / 0.3))
    pop(fr, text_layer('Why is snow', 80, (255, 255, 255), FB, stroke=9, scol=(20, 45, 90), maxw=1040), 540, 1320, t, 0.3)
    pop(fr, text_layer('WHITE?', 190, (255, 255, 255), FB, stroke=13, scol=(30, 80, 160)), 540, 1510, t, 0.8)
    return fr


# ---------- s1: ice cube vs snow pile on a table ----------
STUDIO = gradient([(0, '#1d3c6e'), (0.6, '#4a7bb8'), (1, '#9cc6ea')])
_tr = random.Random(6)
_tiles = []
for _pz in range(-12, 7):
    _base = [hexc('#b98252'), hexc('#c89160'), hexc('#ad7748'), hexc('#c28a58')][_pz % 4]
    for _px in range(-12, 12):
        c = tuple(np.clip(np.array(_base) * _tr.uniform(0.95, 1.04), 0, 255))
        _tiles.append(xform(box(c, 0.8, 0.2, 0.9), (_px * 0.8 + 0.4 + (0.4 if _pz % 2 else 0), -0.1, _pz * 0.9 + 0.45)))
TABLE = merge(*_tiles)

ICE = box((215, 238, 255), 1.15, 1.05, 1.15)
ICE_POS, ICE_ROT = (-0.95, 0.525, 0.3), (0, 0.45, 0)
GIFT_C = hexc('#e2403f'); RIB = hexc('#ffd25a')
GIFT = merge(box(GIFT_C, 0.9, 0.9, 0.9), box(RIB, 0.16, 0.92, 0.92), box(RIB, 0.92, 0.92, 0.16),
             xform(icosphere(RIB, 1, 0.16), (-0.12, 0.5, 0), scale=(1.2, 0.7, 0.8)),
             xform(icosphere(RIB, 1, 0.16), (0.12, 0.5, 0), scale=(1.2, 0.7, 0.8)))
GIFT_POS = (-1.0, 0.21, -0.9)

def snow_pile(seed=2):
    m = lathe([(0.95, 0.0), (0.88, 0.18), (0.66, 0.44), (0.38, 0.64), (0.001, 0.72)], 11, (0, 0, 0), None)
    rng = np.random.default_rng(seed)
    for i, p in enumerate(m.v):
        if p[1] > 0.01: m.v[i] += rng.uniform(-0.04, 0.04, 3).astype(np.float32)
    m.orient(); rs = random.Random(seed)
    m.c = np.array([rs.choice(SNOWS) for _ in m.f], np.float32)
    return m
PILE = snow_pile()
PILE_POS = (0.9, 0.0, 0.2)

def callout(fr, cam, txt, col, at3d, lx, ly, a, size=56):
    """Label above (lx, ly); leader line from just below the label to the 3D point."""
    if a <= 0: return
    pt = cam.project(np.array([at3d], np.float32))[0]
    img = text_layer(txt, size, col, FB, stroke=7, scol=(15, 30, 60))
    cx = clamp(lx, img.shape[1] / 2 + 24, W - img.shape[1] / 2 - 24)
    hw, hh = img.shape[1] / 2, img.shape[0]
    if pt[0] > cx + hw: sx, sy = cx + hw + 6, ly - hh / 2 - 6
    elif pt[0] < cx - hw: sx, sy = cx - hw - 6, ly - hh / 2 - 6
    else: sx, sy = lx, ly
    ov = fr.copy(); cv2.line(ov, (int(sx), int(sy)), (int(pt[0]), int(pt[1])), col, 6, L)
    cv2.circle(ov, (int(pt[0]), int(pt[1])), 11, col, -1, L); cv2.addWeighted(ov, a, fr, 1 - a, 0, fr)
    paste(fr, img, cx, ly - img.shape[0] / 2 - 6, a)

def glass(fr, cam, mesh, pos, rot, scale=1.0, alpha=0.45):
    """See-through solid: shade it on its own layer, blend it only inside its silhouette, then outline it."""
    lay = np.zeros_like(fr); render(lay, cam, [obj(mesh, pos, rot, scale, False)], ambient=0.75, diffuse=0.45, shadows=False)
    msk = np.zeros_like(fr); render(msk, cam, [obj(Mesh(mesh.v, mesh.f, (255, 255, 255)), pos, rot, scale, False)], ambient=1, diffuse=0, shadows=False)
    m = msk[:, :, 0] > 128
    fr[m] = (fr[m] * (1 - alpha) + lay[m] * alpha).astype(np.uint8)
    # bright facet edges
    ed = cv2.Canny(lay, 30, 90) | cv2.Canny((m * 255).astype(np.uint8), 50, 150)
    ed = cv2.dilate(ed, np.ones((3, 3), np.uint8)) > 0
    fr[ed] = (fr[ed] * 0.25 + np.array([245, 252, 255]) * 0.75).astype(np.uint8)
    return m

def s1(t, TM):
    fr = STUDIO.copy(); motes(fr, t, 7, 30, (235, 245, 255), False, (3, 6))
    cam = Cam((0, 3.4, lerp(7.4, 7.0, ease(t / TM['dur']))), (0, 0.1, -0.3))
    ps = 0.4 + 0.6 * bounce((t - 0.05) / 0.6)
    render(fr, cam, [obj(TABLE, casts=False), obj(GIFT, GIFT_POS, (0, 0.5, 0), 0.47), obj(PILE, PILE_POS, (0, 0.3, 0), (ps, ps, ps))],
           shadow_strength=0.5)
    t1 = TM['caps'][1][1]
    ia = smooth((t - (t1 - 0.05)) / 0.4)
    if ia > 0: shadow(fr, cam, ICE_POS[0] + 0.15, ICE_POS[2] - 0.1, 0.72, 0.0, 0.16 * ia)   # faint shadow of the clear cube
    if ia > 0:
        m = glass(fr, cam, ICE, ICE_POS, ICE_ROT, 1.0, 0.42 * ia)
        ys, xs = np.nonzero(m)
        if len(xs):                                                              # two glossy streaks across the cube
            x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
            ov = fr.copy()
            for k, off in enumerate((0.3, 0.45)):
                a0 = (int(lerp(x0, x1, off)), int(lerp(y0, y1, 0.15))); a1 = (int(lerp(x0, x1, off + 0.18)), int(lerp(y0, y1, 0.55)))
                cv2.line(ov, a0, a1, (255, 255, 255), 12 - k * 5, L)
            st = fr.copy(); st[m] = ov[m]; cv2.addWeighted(st, 0.5 * ia, fr, 1 - 0.5 * ia, 0, fr)
    rng = random.Random(3)                                                       # snow glitter
    for j in range(9):
        a = rng.uniform(0, 6.28); r = rng.uniform(0.2, 0.75); y = 0.72 * (1 - (r / 0.95) ** 1.5) * ps
        p = cam.project(np.array([[PILE_POS[0] + r * math.cos(a), y + 0.02, PILE_POS[2] + r * math.sin(a)]], np.float32))[0]
        tw = max(0, math.sin(t * 5 + j * 2.1))
        if tw > 0.2: sparkle(fr, p[0], p[1], 14 * tw * ps, (255, 255, 255))
    a1 = clamp((t - 0.5) / 0.3)
    callout(fr, cam, 'snow: white', (255, 255, 255), (PILE_POS[0], 0.6, PILE_POS[2] + 0.2), 800, 640, a1)
    a2 = clamp((t - t1 - 0.1) / 0.3)
    callout(fr, cam, 'ice: clear!', (180, 230, 255), (ICE_POS[0] + 0.05, 0.95, ICE_POS[2] + 0.2), 280, 640, a2)
    header(fr, ST['label']); kinetic_captions(fr, t, TM); return fr


# ---------- s2: a giant snowflake ----------
def snowflake_mesh(seed=4):
    rng = random.Random(seed); th = 0.12; parts = []
    hexc_ = xform(cylinder((0, 0, 0), 0.36, th * 1.5, 6), (0, 0, -th * 0.75), (math.pi / 2, 0, 0))   # hub a bit thicker than the arms (no coplanar faces)
    parts.append(hexc_)
    for k in range(6):
        a = k * math.pi / 3
        R = lambda p, a=a: xform(p, rot=(0, 0, a))
        parts.append(R(xform(box((0, 0, 0), 1.62, 0.17, th), (0.2 + 0.81, 0, 0))))          # arm starts inside the hub
        tip = lathe([(0.12, 0), (0.001, 0.26)], 4, (0, 0, 0), cap_top=False)
        parts.append(R(xform(tip, (1.8, 0, 0), (0, 0, -math.pi / 2), (1, 1, th / 0.17))))      # pointed tip
        for d, ln in ((0.72, 0.62), (1.25, 0.42)):
            for sg in (-1, 1):
                b = 0.06 if ln > 0.5 else 0.05
                br = xform(box((0, 0, 0), ln, 0.12, th * 0.9), (ln / 2 - 0.05, 0, 0))            # overlaps into the arm
                parts.append(R(xform(br, (d, 0, 0), (0, 0, sg * math.pi / 3))))
    m = merge(*parts)
    m.c = np.array([rng.choice(ICY) for _ in m.f], np.float32)
    return m
FLAKE = snowflake_mesh()
SKY2 = gradient([(0, '#0b1c46'), (0.6, '#21488e'), (1, '#4c7fc4')])

def flake_rot(t): return (0.35 * math.sin(t * 0.9), 0.55 * math.sin(t * 0.7) + 0.25, 0.4 + t * 0.35)

def s2(t, TM):
    fr = SKY2.copy(); motes(fr, t, 11, 60, (230, 240, 255), False, (2, 6))
    cam = Cam((0, 0, lerp(18, 9.4, ease(t / 1.3)) - 0.5 * ease((t - 1.3) / 4.5)), (0, 0, 0))
    pos, rot, sc = (0, 0.62, 0), flake_rot(t), 1.0
    render(fr, cam, [obj(FLAKE, pos, rot, sc)], ambient=0.62, diffuse=0.55, shadows=False)
    P = lambda p: cam.project(_apply(np.array([p], np.float32), pos, rot, sc))[0]
    for k in range(6):                                                           # twinkling tips
        a = k * math.pi / 3; s2d = P((2.04 * math.cos(a), 2.04 * math.sin(a), 0))
        tw = max(0, math.sin(t * 4 + k * 1.9))
        if tw > 0.3 and t > 1.0: sparkle(fr, s2d[0], s2d[1], 22 * tw, (255, 255, 255))
    t1 = TM['caps'][1][1]
    a1 = clamp((t - t1 - 0.5) / 0.3)
    # a front-face point on an arm, and an arm tip
    def face_pt():
        best = None
        for k in range(6):
            a = k * math.pi / 3; p3 = _apply(np.array([(1.0 * math.cos(a), 1.0 * math.sin(a), 0.06)], np.float32), pos, rot, sc)[0]
            s2d = cam.project(np.array([p3], np.float32))[0]
            if best is None or s2d[1] < best[1][1]: best = (p3, s2d)
        return best[0]
    def tip_pt():
        best = None
        for k in range(6):
            a = k * math.pi / 3; p3 = _apply(np.array([(2.04 * math.cos(a), 2.04 * math.sin(a), 0)], np.float32), pos, rot, sc)[0]
            s2d = cam.project(np.array([p3], np.float32))[0]
            if s2d[1] > 1300: continue
            if best is None or s2d[0] > best[1][0]: best = (p3, s2d)
        return best[0]
    callout(fr, cam, 'flat faces', (190, 230, 255), tuple(face_pt()), 280, 330, a1)
    a2 = clamp((t - t1 - 1.2) / 0.3)
    callout(fr, cam, 'sharp edges', (255, 230, 150), tuple(tip_pt()), 760, 1330, a2)
    header(fr, ST['label']); kinetic_captions(fr, t, TM); return fr


# ---------- s3: light bouncing between snow grains ----------
SKY3 = gradient([(0, '#0f2a57'), (0.6, '#24508f'), (1, '#3d6eb0')])
_g = random.Random(8)
GRAINS = []
for iy in range(9):
    for ix in range(7):
        for iz in range(3):
            x = (ix - 3) * 0.62 + _g.uniform(-0.12, 0.12) + (0.31 if iy % 2 else 0)
            y = -iy * 0.55 + _g.uniform(-0.08, 0.08); z = (iz - 2) * 0.6 + _g.uniform(-0.1, 0.1)
            r = _g.uniform(0.24, 0.31)
            gm = rock(_g.choice(ICY), 200 + len(GRAINS), r, 0, 0.22)
            GRAINS.append((gm, (x, y, z), (_g.uniform(0, 3), _g.uniform(0, 3), 0), r, iz == 2))
SUN3 = (150, 330)

def ray_paths(cam):
    front = [(cam.project(np.array([p], np.float32))[0], r) for gm, p, rot, r, fr_ in GRAINS if fr_]
    pts = [(s[0], s[1], cam.f * r / s[2]) for s, r in front]
    top = min(p[1] for p in pts)
    paths = []
    for seed, (sx, steps) in enumerate([(330, 5), (560, 6), (760, 5), (450, 6)]):
        rng = random.Random(40 + seed)
        cur = min([p for p in pts if p[1] < top + 30], key=lambda p: abs(p[0] - sx))
        path = [cur]; going_down = True
        for k in range(steps):
            cand = [p for p in pts if p not in path and 90 < math.hypot(p[0] - cur[0], p[1] - cur[1]) < 230 and p[1] < 1320]
            if k >= steps // 2: going_down = False
            cand = [p for p in cand if (p[1] > cur[1] + 20) == going_down] or cand
            if not going_down and k == steps - 1: cand = [p for p in cand if p[1] < top + 30] or cand
            cur = rng.choice(cand); path.append(cur)
        paths.append(path)
    return paths

def poly_at(pts, s):
    """Points of polyline pts up to arc length s."""
    out = [pts[0]]; acc = 0
    for a, b in zip(pts, pts[1:]):
        d = math.hypot(b[0] - a[0], b[1] - a[1])
        if acc + d >= s:
            k = (s - acc) / d; out.append((a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k)); return out, False
        out.append(b); acc += d
    return out, True

def s3(t, TM):
    fr = SKY3.copy(); motes(fr, t, 13, 30, (220, 235, 255), True, (2, 5))
    cam = Cam((0, 0.2, lerp(7.2, 6.8, ease(t / TM['dur']))), (0, -0.85, 0))
    objs = [obj(gm, p, rot, 1.0) for gm, p, rot, r, f in GRAINS]
    render(fr, cam, objs, ambient=0.62, diffuse=0.55, shadow_strength=0.4)
    add_glow(fr, *SUN3, 110, (255, 230, 150), 0.6); cv2.circle(fr, SUN3, 52, (255, 238, 170), -1, L)
    if not hasattr(s3, 'paths'): s3.paths = ray_paths(Cam((0, 0.2, 7.0), (0, -0.85, 0)))
    for j, path in enumerate(s3.paths):
        t0 = 0.3 + j * 1.05
        if t < t0: continue
        # bounce points on the grain surface facing the incoming ray
        pts = [SUN3]
        for k, (x, y, rp) in enumerate(path):
            px, py = pts[-1]; d = math.hypot(x - px, y - py) or 1
            pts.append((x - (x - px) / d * rp * 0.75, y - (y - py) / d * rp * 0.75))
        ex = pts[-1]; pts.append((ex[0] + 260 + j * 60, ex[1] - 520 + 60 * (j == 3)))           # exits back up and out
        out, done = poly_at(pts, (t - t0) * 900)
        col = [(255, 226, 110), (255, 245, 190), (255, 210, 140), (255, 236, 150)][j]
        fade = clamp(1 - (t - t0 - 2.9) / 0.6)
        if fade <= 0: continue
        ov = fr.copy(); p = np.array(out, np.int32)
        cv2.polylines(ov, [p], False, (40, 30, 10), 14, L); cv2.polylines(ov, [p], False, col, 7, L)
        cv2.addWeighted(ov, 0.95 * fade, fr, 1 - 0.95 * fade, 0, fr)
        for q in out[1:-1] if not done else out[1:-1]:
            sparkle(fr, q[0], q[1], 16 * fade, (255, 255, 255))
        if not done: glow_circle(fr, out[-1][0], out[-1][1], 9, (255, 250, 220))
    header(fr, ST['label']); kinetic_captions(fr, t, TM); return fr


# ---------- s4: all colors in, all colors out ----------
G4, H4 = snow_ground(4, n=60, size=120)
PINES4 = [obj(pine(20 + i, s), (x, H4(x, z) - 0.05, z), (0, i, 0)) for i, (x, z, s) in
          enumerate([(-3.6, -4, 1.5), (-5.5, -8, 1.8), (4.2, -6, 1.6), (6.5, -10, 2.0), (-1.5, -12, 1.7), (2, -15, 2.0)])]
MOUNTS4 = [obj(mountain(60 + i, s), (x, -0.4, z), (0, i, 0), casts=False)
           for i, (x, z, s) in enumerate([(-14, -42, 3.4), (12, -46, 4.0), (30, -36, 2.8)])]
RAINBOW = [(235, 64, 64), (255, 140, 40), (255, 220, 60), (80, 200, 90), (60, 150, 255), (90, 90, 220), (170, 90, 220)]
SUN4 = (170, 330)
HIT = (0.6, None, -0.5)

def band(fr, a, b, k_out=1.0, merge_to_white=False, width=9, alpha=1.0):
    """Rainbow ribbon from a to b (screen). merge_to_white: the colors pull together into one white beam."""
    a, b = np.array(a, float), np.array(b, float); d = b - a; ln = np.linalg.norm(d)
    if ln < 2: return
    n = np.array([-d[1], d[0]]) / ln; ov = fr.copy()
    if merge_to_white:
        m = a + d * 0.35
        for i, c in enumerate(RAINBOW):
            o = (i - 3) * width * 0.8
            cv2.line(ov, tuple((a + n * o * 0.2).astype(int)), tuple(m.astype(int)), c, width, L)
        if ln > 0:
            cv2.line(ov, tuple(m.astype(int)), tuple(b.astype(int)), (170, 210, 250), 18, L)
            cv2.line(ov, tuple(m.astype(int)), tuple(b.astype(int)), (255, 255, 255), 11, L)
    else:
        for i, c in enumerate(RAINBOW):
            o = (i - 3) * width
            cv2.line(ov, tuple((a + n * o).astype(int)), tuple((b + n * o).astype(int)), c, width + 1, L)
    cv2.addWeighted(ov, alpha, fr, 1 - alpha, 0, fr)

def s4(t, TM):
    fr = sun_sky(WSKY[0][1], WSKY[1][1], WSKY[2][1], sun=SUN4, sun_col=(255, 240, 210))
    cam = Cam((0, 1.6, lerp(6.4, 6.0, ease(t / TM['dur']))), (0, 0.6, -3))
    render(fr, cam, [obj(G4, casts=False)] + PINES4 + MOUNTS4, fog=(HAZE, 12, 55), shadow_strength=0.45)
    hp3 = (HIT[0], H4(HIT[0], HIT[2]) + 0.02, HIT[2])
    hp = cam.project(np.array([hp3], np.float32))[0][:2]
    t1, t2 = TM['caps'][1][1], TM['caps'][2][1]
    # incoming sunlight: a ribbon of every color
    k = ease((t - 0.25) / 1.2)
    if k > 0:
        dv = hp - np.array(SUN4); a = np.array(SUN4, float) + dv / np.linalg.norm(dv) * 60
        band(fr, a, a + (hp - a) * k)
        if k > 0.98: add_glow(fr, hp[0], hp[1], 45, (255, 255, 240), 0.6)
    if t < t1 + 0.3:
        la = clamp((t - 0.8) / 0.3) * clamp((t1 + 0.3 - t) / 0.3)
        img = text_layer('all the colors', 56, (255, 255, 255), FB, stroke=7, scol=(20, 40, 80))
        tgt = np.array(SUN4) + (hp - np.array(SUN4)) * 0.55
        if la > 0:
            ov = fr.copy(); p0, p1 = (int(tgt[0] - 50), int(tgt[1] + 330)), (int(tgt[0] - 8), int(tgt[1] + 14))
            cv2.line(ov, p0, p1, (20, 40, 80), 11, L); cv2.line(ov, p0, p1, (255, 255, 255), 5, L)
            cv2.circle(ov, p1, 13, (20, 40, 80), -1, L); cv2.circle(ov, p1, 9, (255, 255, 255), -1, L); cv2.addWeighted(ov, la, fr, 1 - la, 0, fr)
        paste(fr, img, clamp(tgt[0] - 50, 230, 850), tgt[1] + 370, la)
    # bounced back out: every color together -> white
    kb = ease((t - t1) / 1.0)
    if kb > 0:
        for j, ang in enumerate((-115, -95, -75, -55, -35)):
            ln = (330 + 70 * (j % 2)) * kb; rad = math.radians(ang)
            band(fr, hp, hp + ln * np.array([math.cos(rad), math.sin(rad)]), merge_to_white=True, width=7, alpha=0.95)
        add_glow(fr, hp[0], hp[1], 70, (255, 255, 255), 0.7 * kb)
    # payoff: colors + ... = white
    ke = clamp((t - t2 - 0.4) / 0.35)
    if ke > 0:
        y = 310; x0 = 320
        for i, c in enumerate(RAINBOW):
            r = int(26 * back(ke)); cv2.circle(fr, (x0 + i * 62, y), r + 5, (30, 45, 80), -1, L); cv2.circle(fr, (x0 + i * 62, y), r, c, -1, L)
        pop(fr, text_layer('=', 90, (255, 255, 255), FB, stroke=8, scol=(30, 45, 80)), x0 + 7 * 62 + 8, y - 6, t, t2 + 0.55)
        if t > t2 + 0.75:
            rr = int(44 * back((t - t2 - 0.75) / 0.35))
            add_glow(fr, 850, y, 40, (255, 255, 255), 0.6)
            cv2.circle(fr, (850, y), rr + 6, (30, 45, 80), -1, L); cv2.circle(fr, (850, y), rr, (255, 255, 255), -1, L)
    motes(fr, t, 17, 40, (255, 255, 255), False, (2, 5))
    header(fr, ST['label']); kinetic_captions(fr, t, TM); return fr


# ---------- s5: the blue hole ----------
G5, H5 = snow_ground(9, h=lambda x, z: 0.12 * math.sin(x * 0.3 + 1) * math.cos(z * 0.25), n=60, size=120)
RIM_Y, HOLE_R, N5 = 1.25, 0.62, 16
def snowbank():
    prof = [(HOLE_R, RIM_Y), (HOLE_R + 0.38, RIM_Y + 0.03), (1.5, 1.05), (2.2, 0.65), (2.8, 0.25), (3.1, -0.25)]
    m = lathe(prof, N5, (0, 0, 0), cap_top=False, cap_bottom=False)
    rng = np.random.default_rng(3)
    for i, p in enumerate(m.v):
        if math.hypot(p[0], p[2]) > HOLE_R + 0.2: m.v[i] += rng.uniform(-0.05, 0.05, 3).astype(np.float32)
    m.orient(); rs = random.Random(5); m.c = np.array([rs.choice(SNOWS) for _ in m.f], np.float32)
    return m
BANK = snowbank()
SNOW_CAP = cylinder(SNOWS[0], HOLE_R + 0.01, 0.02, N5)
WALL_COLS = [(244, 248, 255), (210, 236, 252), (150, 210, 248), (90, 165, 240), (45, 110, 230), (25, 70, 200)]
def hole_wall(depth, glow):
    rings = 6; prof = [(HOLE_R, RIM_Y - depth * (1 - k / rings)) for k in range(rings + 1)]
    m = lathe(prof, N5, (0, 0, 0), cap_bottom=False, cap_top=False)
    m.f = m.f[:, ::-1].copy()                                   # wind inward: we see the inside of the hole
    cen = m.v[m.f].mean(1); cols = []
    for p in cen:
        f = clamp((RIM_Y - p[1]) / 0.75) * 5
        i = min(4, int(f)); c = lerpc(WALL_COLS[i], WALL_COLS[i + 1], f - i)
        cols.append(lerpc((236, 240, 248), c, glow))
    m.c = np.array(cols, np.float32); m.e[:] = True
    floor = cylinder(lerpc((236, 240, 248), WALL_COLS[-1], glow), HOLE_R + 0.01, 0.02, N5)
    floor.e[:] = True
    return m, floor
PINES5 = [obj(pine(50 + i, s), (x, H5(x, z) - 0.05, z), (0, i, 0)) for i, (x, z, s) in
          enumerate([(-3.8, -9.5, 1.15), (3.9, -8.5, 1.6), (-1.4, -13, 1.8), (2.0, -16, 2.0), (-6.5, -12, 1.9), (7, -14, 2.1)])]
MOUNTS5 = [obj(mountain(70 + i, s), (x, -0.4, z), (0, i, 0), casts=False)
           for i, (x, z, s) in enumerate([(-20, -40, 3.0), (8, -46, 4.0), (26, -40, 3.2)])]

def s5(t, TM):
    fr = sun_sky('#4f86cf', '#9cc6ef', '#e2f0ff', sun=(860, 360), sun_col=(255, 236, 200))
    cam = Cam((0, 2.7, lerp(4.0, 3.7, ease(t / TM['dur']))), (0, 0.95, -2.0))
    t1 = TM['caps'][1][1]
    dig = ease((t - 1.0) / 1.1); depth = max(0.02, 1.15 * dig)
    glow = smooth((t - 1.3) / 1.5)
    wall, floor = hole_wall(depth, glow)
    objs = [obj(G5, casts=False), obj(BANK, (0, 0, 0))] + PINES5 + MOUNTS5
    if dig > 0.03: objs += [obj(wall, casts=False), obj(floor, (0, RIM_Y - depth - 0.02, 0), casts=False)]
    else: objs.append(obj(SNOW_CAP, (0, RIM_Y - 0.02, 0), casts=False))           # untouched snow before the poke
    render(fr, cam, objs, fog=(HAZE, 12, 55), shadow_strength=0.45)
    if glow > 0: glow_at(fr, cam, (0, RIM_Y - 0.4, 0), 60, (60, 140, 255), 0.3 * glow * (0.85 + 0.15 * math.sin(t * 3)))
    a1 = clamp((t - t1 - 0.3) / 0.3)
    callout(fr, cam, 'red soaked up', (255, 150, 140), (-HOLE_R * 0.72, RIM_Y - 0.08, -HOLE_R * 0.69), 250, 880, a1, 52)
    a2 = clamp((t - t1 - 1.9) / 0.3)
    callout(fr, cam, 'more blue left!', (140, 200, 255), (HOLE_R * 0.1, RIM_Y - 0.42, -HOLE_R * 0.99), 790, 880, a2, 52)
    motes(fr, t, 19, 40, (255, 255, 255), False, (2, 5))
    header(fr, ST['label']); kinetic_captions(fr, t, TM); return fr


# ---------- end card ----------
def s6(t):
    fr = gradient([(0, '#0c1f4d'), (1, '#2c5aa0')]); motes(fr, t, 23, 60, (235, 245, 255), False, (2, 6))
    cam = Cam((0, 0, 6), (0, 0, 0))
    render(fr, cam, [obj(FLAKE, (0, 1.3, 0), (0.3, 0.5 * math.sin(t * 1.5), t * 0.8), 0.5 * bounce(t / 0.6))], ambient=0.68, diffuse=0.5, shadows=False)
    pop(fr, text_layer('Follow', 70, (255, 255, 255), FB), 540, 920, t, 0.2)
    pop(fr, text_layer('WHYZZLE', 160, (255, 214, 140), FB, stroke=8, scol=(20, 30, 70)), 540, 1060, t, 0.4)
    pop(fr, text_layer('for something new every day.', 56, (220, 232, 255), FM), 540, 1190, t, 0.7)
    return fr


def build(TM):
    return [s0, lambda t: s1(t, TM[1]), lambda t: s2(t, TM[2]), lambda t: s3(t, TM[3]),
            lambda t: s4(t, TM[4]), lambda t: s5(t, TM[5]), s6]
