import math, random, numpy as np, cv2
from lib import *
from lib3d import *

MOOD = 'upbeat'; MUSIC_VOL = 0.2
SAME_VIEW = {2}            # shot 2 continues shot 1's skin cutaway
SFX = [(0, 1.0, 'pop'), (2, 1, 'pop'), (3, 0.85, 'pop')]
SFX_VOL = 0.5
ST = SERIES['body']

SKIN, SKIN2 = hexc('#f6c1a1'), hexc('#efb291')
EPI, DERM, FAT, FAT2 = hexc('#f0a283'), hexc('#ec8e8b'), hexc('#ffd98a'), hexc('#ffe9b8')
HAIR, SHEATH, BULB = hexc('#4a3226'), hexc('#fbe0d2'), hexc('#f7c9b5')
MUSCLE, MUSCLE2 = hexc('#d9434f'), hexc('#ec6470')
FUR, FUR2, FUR3 = hexc('#f08a3c'), hexc('#f7a65c'), hexc('#ffe2c0')
SNOW, SNOW2 = hexc('#f4f8ff'), hexc('#dfe9f7')


# ---------- helpers ----------
def proj(cam, p): return cam.project(np.array([p], np.float32))[0]


def push_cam(eye, tgt, k, amt=0.08, fov=50):
    """Straight dolly toward the target (no sideways motion)."""
    e, t_ = np.array(eye, float), np.array(tgt, float)
    return Cam(tuple(t_ + (e - t_) * (1 - amt * k)), tuple(t_), fov=fov)


def callout(fr, txt, col, pt, lx, ly, a, size=50):
    if a <= 0: return
    img = text_layer(txt, size, col, FB, stroke=6, scol=(30, 10, 25))
    cx = clamp(lx, img.shape[1] / 2 + 30, W - img.shape[1] / 2 - 30)
    ov = fr.copy()
    end_y = ly + (img.shape[0] / 2 - 6 if pt[1] > ly else -img.shape[0] / 2 + 6)
    cv2.line(ov, (int(cx), int(end_y)), (int(pt[0]), int(pt[1])), col, 6, L)
    cv2.circle(ov, (int(pt[0]), int(pt[1])), 11, col, -1, L)
    cv2.addWeighted(ov, a, fr, 1 - a, 0, fr)
    paste(fr, img, cx, ly, a)


def sheet(V, color, ref, emis=False):
    """Grid of vertices V[rows, cols, 3] -> mesh with every face wound toward ref (a vector, or 'up')."""
    V = np.asarray(V, np.float32); R, C = V.shape[:2]; idx = np.arange(R * C).reshape(R, C)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel()
    f = np.concatenate([np.stack([a, c, b], 1), np.stack([b, c, d], 1)])
    v = V.reshape(-1, 3); n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    flip = (n @ np.array(ref, np.float32)) < 0; f[flip] = f[flip][:, [0, 2, 1]]
    if callable(color):
        cols = np.array([color(p) for p in v[f].mean(1)], np.float32)
    else:
        cols = np.array(color, np.float32)
    m = Mesh(v, f, cols)
    if emis: m.e[:] = True
    return m


def rod(mesh, p0, p1, r=1.0, zs=None, casts=True):
    """Place a +y unit-length mesh (cylinder of length 1) from p0 to p1. zs flattens it along world z
    (only for rods lying in the z = 0 cut plane)."""
    p0, p1 = np.array(p0, float), np.array(p1, float); dv = p1 - p0; Ln = float(np.linalg.norm(dv)); u = dv / Ln
    rz = -math.asin(clamp(u[0], -1, 1)); rx = math.atan2(u[2], u[1])
    return obj(mesh, tuple(p0), (rx, 0, rz), (r, Ln, r if zs is None else zs), casts)


UNIT_CYL = cylinder((255, 255, 255), 1.0, 1.0, 8)
def cyl_mesh(col, n=8):
    return cylinder(col, 1.0, 1.0, n)
HAIR_CYL = cyl_mesh(HAIR, 6)
SHEATH_CYL = cyl_mesh(SHEATH, 10)
HAIR_TAPER = lathe([(1.0, 0), (0.8, 0.6), (0.35, 1.0)], 6, HAIR)


def hair_dir(theta, phi):
    return np.array([math.sin(theta) * math.cos(phi), math.cos(theta), math.sin(theta) * math.sin(phi)])


# ---------- skin landscape (s0, s4): a heightfield of skin with hairs and bumps ----------
def make_hairs(seed, x0, x1, z0, z1, step, phi0=0.25):
    rng = random.Random(seed); out = []
    z = z0
    while z <= z1:
        x = x0 + rng.uniform(0, step)
        while x <= x1:
            out.append((x + rng.uniform(-0.25, 0.25) * step, z + rng.uniform(-0.25, 0.25) * step,
                        phi0 + rng.uniform(-0.35, 0.35), rng.uniform(0, 0.35), rng.uniform(0.85, 1.15)))
            x += step
        z += step
    return out


def bump_field(hairs, ks, amp, sig):
    """Returns h(x, z) (vectorised) for bumps sitting just downhill of each hair's lean."""
    cx = np.array([h[0] for h in hairs]); cz = np.array([h[1] for h in hairs])   # each hair sits on the peak of its bump
    a = np.array(ks) * amp
    def hf(x, z):
        x = np.asarray(x, float); z = np.asarray(z, float)
        d2 = (x[..., None] - cx) ** 2 + (z[..., None] - cz) ** 2
        return (a * np.exp(-d2 / sig ** 2)).sum(-1)
    return hf


def skin_color(seed):
    def f(p):
        r = (math.sin(p[0] * 3.1 + seed) + math.sin(p[2] * 2.7 + 1.3 * seed)) * 0.5
        return SKIN if r < 0.35 else SKIN2
    return f


def skin_field(hairs, ks, x0, x1, z0, z1, step, amp, sig, seed=0):
    hf = bump_field(hairs, ks, amp, sig)
    xs = np.arange(x0, x1 + 1e-6, step); zs = np.arange(z0, z1 + 1e-6, step)
    X, Z = np.meshgrid(xs, zs); Y = hf(X, Z)
    return sheet(np.stack([X, Y, Z], -1), skin_color(seed), (0, 1, 0)), hf


def hair_objs(hairs, ks, hf, length, r, th0, th1, sink=0.12):
    objs = []
    for (x, z, phi, _, s), k in zip(hairs, ks):
        th = lerp(th0, th1, k); y = float(hf(x, z)) - sink
        p0 = np.array([x, y, z]); p1 = p0 + hair_dir(th, phi) * (length * s + sink)
        objs.append(rod(HAIR_TAPER, p0, p1, r))
    return objs


def stagger(t, t0, hairs, dur=0.5):
    return [max(0.0, bounce((t - t0 - h[3]) / dur)) if t > t0 + h[3] else 0.0 for h in hairs]


S0_HAIRS = make_hairs(3, -5.5, 5.5, -4.6, 1.6, 1.05)
ICE = gradient([(0, '#7cc7f2'), (0.6, '#cdeafb'), (1, '#eef8ff')])
def s0(t):
    fr = ICE.copy()
    cam = push_cam((0.4, 4.4, 4.6), (0.0, 0.0, -1.8), ease(t / 2.6), 0.12)
    ks = stagger(t, 0.85, S0_HAIRS)
    field, hf = skin_field(S0_HAIRS, ks, -6.5, 6.5, -10, 5.0, 0.26, 0.34, 0.38, 1)
    objs = [obj(field, casts=False)] + hair_objs(S0_HAIRS, ks, hf, 1.1, 0.032, math.radians(68), math.radians(10))
    render(fr, cam, objs, fog=(hexc('#eef8ff'), 7, 14))
    motes(fr, t, 10, 60, (255, 255, 255), False, (3, 8))
    header(fr, ST['label'], clamp(t / 0.3))
    pop(fr, text_layer('Why do we get', 74, (255, 255, 255), FB, stroke=8, scol=(40, 20, 60), maxw=1040), 540, 1340, t, 0.3)
    pop(fr, text_layer('GOOSEBUMPS?', 132, (255, 214, 80), FB, stroke=11, scol=(90, 30, 60), maxw=1060), 540, 1500, t, 0.8, 0.45)
    return fr


# ---------- skin cutaway (s1, s2): everything cut at the z = 0 plane ----------
X0, X1, ZB = -1.9, 2.1, -2.4
EPI_B, DERM_B, FAT_B = -0.28, -1.9, -2.7
HERO = (0.0, 0.0)                      # hero hair exits the skin on the cut plane
BG_HAIRS = [(-1.3, -0.9, 0.15), (1.5, -1.2, 0.35), (-0.5, -1.9, 0.2), (0.9, -2.0, 0.0), (-1.5, -2.0, 0.3), (1.3, -0.5, 0.1)]
ANCHOR = np.array([0.95, -0.16, 0.0])  # where the little muscle grabs the skin (under the epidermis)
LF = 1.45                               # follicle length below the surface
FAT_CELLS = [(x, y) for y in (-2.12, -2.48) for x in np.arange(-1.6 + (0.0 if y > -2.3 else 0.3), 1.95, 0.62)]


def cut_hf(k):
    cs = [(HERO[0], HERO[1])] + [(x, z) for x, z, p in BG_HAIRS]
    def hf(x, z):
        x = np.asarray(x, float); z = np.asarray(z, float); out = np.zeros(np.broadcast(x, z).shape)
        for i, (cx, cz) in enumerate(cs):
            out = out + (0.36 if i == 0 else 0.2) * k * np.exp(-((x - cx) ** 2 + (z - cz) ** 2) / (0.42 if i == 0 else 0.34) ** 2)
        return out
    return hf


def theta_of(k): return math.radians(lerp(58, 6, k))


def slab(k):
    hf = cut_hf(k); xs = np.linspace(X0, X1, 21); zs = np.linspace(ZB, 0, 13)
    X, Z = np.meshgrid(xs, zs)
    parts = [sheet(np.stack([X, hf(X, Z), Z], -1), skin_color(2), (0, 1, 0))]
    def layer_faces(along, fixed, axis, top_fn, bot, rows, col):
        # vertical strip on plane axis = fixed, spanning `along`, from top_fn to bot
        G = []
        for r in range(rows + 1):
            row = []
            for u in along:
                top = top_fn(u); y = lerp(top, bot, r / rows)
                row.append((u, y, fixed) if axis == 'z' else (fixed, y, u))
            G.append(row)
        return sheet(G, col, (0, 0, 1) if axis == 'z' else (1, 0, 0))
    ftop = lambda u: float(hf(u, 0.0)); rtop = lambda u: float(hf(X1, u))
    for along, fixed, axis, top in ((xs, 0.0, 'z', ftop), (zs, X1, 'x', rtop)):
        parts.append(layer_faces(along, fixed, axis, top, EPI_B, 2, EPI))
        parts.append(layer_faces(along, fixed, axis, lambda u: EPI_B, DERM_B, 6, DERM))
        parts.append(layer_faces(along, fixed, axis, lambda u: DERM_B, FAT_B, 3, FAT))
    return merge(*parts), hf


MUSCLE_M = lathe([(0.55, 0), (0.8, 0.15), (1.0, 0.5), (0.8, 0.85), (0.55, 1.0)], 10, MUSCLE)
for _i in range(len(MUSCLE_M.c)): MUSCLE_M.c[_i] = MUSCLE if (_i // 2) % 2 else MUSCLE2
BULB_M = icosphere(BULB, 1, 1.0)
CELL_M = icosphere(FAT2, 1, 1.0)
CUT_BG = gradient([(0, '#2a0f22'), (1, '#5a2444')])


def hero_parts(k, hf):
    th = theta_of(k); d = np.array([math.sin(th), math.cos(th), 0.0])
    E = np.array([HERO[0], float(hf(HERO[0], HERO[1])), 0.0]); R = E - d * LF
    A = E - d * (LF * 0.55)
    mlen = float(np.linalg.norm(ANCHOR - A)); thick = 0.12 * math.sqrt(1.75 / mlen)
    u = (ANCHOR - A) / mlen
    objs = [rod(SHEATH_CYL, R, E - d * 0.07, 0.15, 0.02, casts=False),          # pocket: a flat lane on the cut face
            obj(BULB_M, tuple(R), (0, 0, 0), (0.2, 0.2, 0.2), casts=False),        # bulb wraps the hair root
            rod(HAIR_CYL, R + d * 0.05, E, 0.055, 0.1, casts=False),              # hair runs down the middle of the pocket
            rod(HAIR_TAPER, E - d * 0.1, E + d * 1.35, 0.06, casts=False),
            rod(MUSCLE_M, A - u * 0.06, ANCHOR + u * 0.1, thick, 0.06, casts=False)]   # ends dig into follicle and epidermis
    return objs, E, R, A


def cut_scene(fr, t, k, push):
    tgt = (0.1, -1.3, -0.5)
    cam = Cam(orbit(tgt, lerp(10.6, 9.6, push), 18, 15), tgt, fov=50)
    m, hf = slab(k)
    objs = [obj(m, casts=False)]
    objs += [obj(CELL_M, (x, y, 0.0), (0, 0, 0), (0.26, 0.15, 0.05), casts=False) for x, y in FAT_CELLS]
    hero, E, R, A = hero_parts(k, hf); objs += hero
    th = theta_of(k)
    for x, z, p in BG_HAIRS:
        y = float(hf(x, z)) - 0.1; p0 = np.array([x, y, z])
        objs.append(rod(HAIR_TAPER, p0, p0 + hair_dir(th, p) * 1.3, 0.055, casts=False))
    render(fr, cam, objs)
    return cam, E, R, A


def s1(t, TM):
    fr = CUT_BG.copy(); motes(fr, t, 1, 35, (255, 190, 210), True, (2, 6))
    cam, E, R, A = cut_scene(fr, t, 0.0, 0.5 * ease(t / TM['dur']))
    t2 = TM['caps'][1][1]
    callout(fr, 'hair pocket', (255, 236, 220), proj(cam, tuple((R + E) / 2 + np.array([-0.08, 0, 0.1]))), 250, 1010, clamp((t - 1.0) / 0.3))
    callout(fr, 'tiny muscle', (255, 150, 160), proj(cam, tuple((A + ANCHOR) / 2 + np.array([0, 0, 0.1]))), 780, 1010, clamp((t - t2) / 0.3))
    header(fr, ST['label']); kinetic_captions(fr, t, TM); return fr


def s2(t, TM):
    fr = CUT_BG.copy(); motes(fr, t, 2, 60, (255, 255, 255), False, (3, 7))
    tsq = TM['caps'][0][1] + 1.1
    k = ease((t - tsq) / 1.0)
    cam, E, R, A = cut_scene(fr, t, k, 0.5 + 0.5 * ease(t / TM['dur']))
    callout(fr, 'squeeze!', (255, 150, 160), proj(cam, tuple((A + ANCHOR) / 2 + np.array([0, 0, 0.1]))), 780, 1010, clamp((t - tsq) / 0.3))
    tb = TM['caps'][1][1]
    hf = cut_hf(k); bp = proj(cam, (0.2, float(hf(0.2, 0.0)) + 0.01, 0.0))
    callout(fr, 'bump!', (255, 214, 80), bp, 830, 470, clamp((t - tb - 1.1) / 0.3))
    header(fr, ST['label']); kinetic_captions(fr, t, TM); return fr


# ---------- s3: a low-poly cat in the snow puffs up its fur ----------
BODY_C, BODY_R = np.array([0.0, 1.02, 0.0]), np.array([1.1, 0.56, 0.58])
HEAD_C, HEAD_R = np.array([1.22, 1.5, 0.0]), 0.46
TAIL0, TAIL1 = np.array([-0.95, 1.15, 0.0]), np.array([-1.45, 2.15, 0.0])


def _fur_cones(n_pts, center, radii, skip, seed):
    rng = random.Random(seed); out = []
    for p in n_pts:
        nrm = p / radii ** 2; nrm = nrm / np.linalg.norm(nrm)
        if skip(nrm): continue
        out.append((center + p * 0.97, nrm, rng.random()))
    return out


_SP = icosphere((0, 0, 0), 2, 1.0).v
_SP2 = _SP @ np.array(__import__("lib3d")._rot(0.31, 0.47, 0.19)).T     # second, rotated set for denser fur
BODY_FUR = _fur_cones(np.concatenate([_SP, _SP2]) * BODY_R, BODY_C, BODY_R, lambda n: n[1] < -0.45, 1)
HEAD_FUR = _fur_cones(np.concatenate([_SP, _SP2]) * HEAD_R, HEAD_C, np.array([HEAD_R] * 3), lambda n: n[0] > 0.3 or n[1] < -0.5 or (n[1] > 0.6 and abs(n[2]) > 0.25), 2)
STRAND = lathe([(0.001, 0), (0.55, 0.2), (0.4, 0.65), (0.001, 1.0)], 5, FUR)
STRAND2 = lathe([(0.001, 0), (0.55, 0.2), (0.4, 0.65), (0.001, 1.0)], 5, FUR2)
BACK = np.array([-1.0, -0.25, 0.0])


def strand(base, nrm, k, ln, wd, j, back=BACK):
    tg = back - nrm * float(np.dot(back, nrm)); tn = np.linalg.norm(tg)
    tg = tg / tn if tn > 1e-3 else nrm
    d = tg * (1 - lerp(0.12, 0.8, k)) + nrm * lerp(0.12, 0.8, k); d = d / np.linalg.norm(d)
    return rod(STRAND2 if j < 0.4 else STRAND, base - nrm * 0.04, base - nrm * 0.04 + d * ln, wd)


def fluff_shell(seed, sub=2):
    m = rock((0, 0, 0), seed, 1.0, sub, 0.13)
    cen = m.v[m.f].mean(1); rng = np.random.default_rng(seed)
    m.c = np.where((rng.random(len(m.f)) < 0.35)[:, None], np.array(FUR2, np.float32), np.array(FUR, np.float32))
    m.c[cen[:, 1] > 0.75] = np.array(hexc('#ffb878'), np.float32)
    return m
BODY_SHELL = fluff_shell(5); HEAD_SHELL = fluff_shell(6, 1)
CLUMP = icosphere(hexc('#ffb878'), 1, 1.0); CLUMP2 = icosphere(FUR2, 1, 1.0)
TAIL_FLUFF = lathe([(0.5, -0.05), (1.0, 0.2), (1.0, 0.75), (0.6, 1.0), (0.001, 1.08)], 9, FUR, 7, 0.08)
LEG = lathe([(0.15, 0), (0.12, 0.45), (0.17, 0.86)], 7, FUR)


def cat_objs(k):
    s = 1 + 0.05 * k; objs = []
    objs.append(obj(icosphere(FUR, 2, 1.0), tuple(BODY_C), (0, 0, 0), tuple(BODY_R * s)))
    objs.append(obj(icosphere(FUR3, 1, 1.0), tuple(BODY_C + np.array([0.25, -0.2, 0.33])), (0, 0, 0), (0.6, 0.32, 0.25)))  # belly patch
    for x in (-0.62, 0.62):
        for z in (-0.27, 0.27):
            objs.append(obj(LEG, (x, 0.0, z)))
            objs.append(obj(icosphere(FUR3, 1, 1.0), (x + 0.06, 0.07, z), (0, 0, 0), (0.22, 0.09, 0.17)))
    objs.append(obj(icosphere(FUR, 2, HEAD_R), tuple(HEAD_C)))
    objs.append(obj(icosphere(FUR3, 1, 1.0), tuple(HEAD_C + np.array([0.33, -0.13, 0])), (0, 0, 0), (0.17, 0.14, 0.24)))  # muzzle
    for z in (-0.22, 0.22):
        objs.append(obj(cone(FUR, 0.17, 0.36, 5), (HEAD_C[0] - 0.05, HEAD_C[1] + 0.33, z), (0, 0, -0.12)))
        e = HEAD_C + np.array([0.36, 0.1, z * 0.95])
        objs.append(obj(icosphere((255, 255, 255), 1, 0.11), tuple(e)))
        objs.append(obj(icosphere((30, 24, 30), 1, 0.07), tuple(e + np.array([0.06, 0.0, 0.0]))))
    objs.append(obj(icosphere(hexc('#ff8fa3'), 1, 0.06), tuple(HEAD_C + np.array([HEAD_R + 0.02, -0.06, 0]))))
    tr = 0.11 * (1 + 1.4 * k)
    objs.append(rod(TAIL_FLUFF, TAIL0, TAIL1, tr))
    if k > 0.02:
        objs.append(obj(BODY_SHELL, tuple(BODY_C + np.array([0, 0.04 * k, 0])), (0, 0, 0), tuple(BODY_R * lerp(0.97, 1.3, k))))
    else:
        for p, nrm, j in BODY_FUR:
            objs.append(strand(p, nrm, 0.0, 0.24 * (0.8 + 0.4 * j), 0.09, j))
    return objs


def snow_h(x, z):
    r = np.hypot(x, z); w = np.clip((r - 3.0) / 3.0, 0, 1)
    return w * (0.35 * np.sin(x * 0.7) * np.cos(z * 0.6) + 0.25)


_xs = np.arange(-12, 12.01, 0.5); _zs = np.arange(-16, 4.01, 0.5); _X, _Z = np.meshgrid(_xs, _zs)
SNOWFIELD = sheet(np.stack([_X, snow_h(_X, _Z), _Z], -1), lambda p: SNOW if (int(p[0] * 2) + int(p[2] * 2)) % 3 else SNOW2, (0, 1, 0))


def snowy_pine(seed, s):
    t = tree(seed, 1.0)
    cap = xform(lathe([(0.2, 0.75), (0.001, 1.17)], 7, (250, 252, 255)), scale=1.0)
    return xform(merge(t, cap), scale=s)


PINES = [obj(snowy_pine(i, s), (x, float(snow_h(x, z)) - 0.05, z), casts=False)
         for i, (x, z, s) in enumerate([(-5.5, -7, 2.2), (-2.8, -10, 2.6), (2.5, -9, 2.4), (5.8, -6.5, 2.0), (8.5, -11, 2.8), (-8.5, -11, 2.7), (0.2, -13, 3.0)])]
WINTER = gradient([(0, '#86b8e8'), (0.6, '#cfe3f7'), (1, '#f2f7ff')])


def s3(t, TM):
    fr = WINTER.copy()
    tp = 0.75; k = max(0.0, bounce((t - tp) / 0.7)) if t > tp else 0.0
    cam = push_cam((3.6, 2.3, 7.0), (0.1, 1.15, 0.0), ease(t / TM['dur']), 0.08)
    render(fr, cam, [obj(SNOWFIELD, casts=False)] + PINES + cat_objs(k), fog=(hexc('#eef4fc'), 9, 20))
    if k > 0:
        ta = TM['caps'][1][1]
        a = clamp((t - ta) / 0.4)
        for i, p in enumerate([(-0.6, 0.7, 0.25), (0.0, 0.78, 0.3), (0.6, 0.7, 0.3), (-1.0, 0.25, 0.3), (0.9, 0.35, 0.4)]):
            puff(fr, cam, tuple(BODY_C + np.array(p)), 0.34 + 0.04 * math.sin(t * 3 + i), (255, 160, 80), 0.5 * a)
            glow_at(fr, cam, tuple(BODY_C + np.array(p)), 22, (255, 150, 60), 0.25 * a * (0.8 + 0.2 * math.sin(t * 4 + i)))
        callout(fr, 'warm air', (255, 196, 120), proj(cam, tuple(BODY_C + np.array([0.0, 0.78, 0.3]))), 560, 600, a)
    motes(fr, t, 11, 55, (255, 255, 255), False, (3, 8))
    header(fr, ST['label']); kinetic_captions(fr, t, TM); return fr


# ---------- s4: our skin, nearly bare ----------
S4_HAIRS = make_hairs(9, -4.5, 4.5, -6.5, 2.0, 1.25, phi0=-0.4)
WARM = gradient([(0, '#ff9ab4'), (0.6, '#ffd0c4'), (1, '#fff0e6')])
def s4(t, TM):
    fr = WARM.copy()
    cam = push_cam((-1.2, 4.6, 5.2), (0.2, 0.0, -1.0), ease(t / TM['dur']), 0.1)
    t2 = TM['caps'][1][1]
    ks = stagger(t, t2 + 0.3, S4_HAIRS, 0.5)
    field, hf = skin_field(S4_HAIRS, ks, -5.5, 5.5, -7.5, 3.0, 0.22, 0.34, 0.36, 4)
    objs = [obj(field, casts=False)] + hair_objs(S4_HAIRS, ks, hf, 0.5, 0.03, math.radians(70), math.radians(12), 0.1)
    render(fr, cam, objs, fog=(hexc('#fff0e6'), 7, 13))
    i0 = min(range(len(S4_HAIRS)), key=lambda i: sum((proj(cam, (S4_HAIRS[i][0], 0.0, S4_HAIRS[i][1]))[:2] - np.array([560, 820])) ** 2))
    h0 = S4_HAIRS[i0]; th0 = lerp(math.radians(70), math.radians(12), ks[i0])
    hp = np.array([h0[0], float(hf(h0[0], h0[1])) - 0.1, h0[1]]) + hair_dir(th0, h0[2]) * 0.3
    callout(fr, 'barely any fur', (255, 245, 235), proj(cam, tuple(hp)), 540, 560,
            clamp((t - 0.6) / 0.3) * clamp((t2 + 0.3 - t) / 0.3), size=54)
    header(fr, ST['label']); kinetic_captions(fr, t, TM); return fr


# ---------- s5: a song gives you chills ----------
def table(col_a, col_b, w=11.0, z0=-5.0, z1=4.0, gap='#3a1a2a'):
    d = z1 - z0; zc = (z0 + z1) / 2
    out = [obj(box(hexc(gap), w, 0.3, d + 2.0), (0, -0.45, zc - 1.0), casts=False)]
    n = int(w / 1.1); pw = w / n; ns = max(1, int(math.ceil(d / 0.8))); sl = d / ns
    for i in range(n):
        pb = box(hexc(col_a if i % 2 else col_b), pw - 0.04, 0.3, sl + 0.002)
        for j in range(ns):
            out.append(obj(pb, (-w / 2 + pw * (i + 0.5), -0.15, z0 + sl * (j + 0.5)), casts=False))
    return out


TABLE = table('#b0784e', '#c2885a', 12, -5, 5.5)
SPK_BODY = box(hexc('#2fb5a8'), 2.0, 3.0, 1.2)
SPK_TRIM = box(hexc('#238c83'), 2.08, 0.12, 1.28)
RIM = lathe([(0.001, 0), (1.0, 0), (1.0, 0.06), (0.001, 0.06)], 16, hexc('#1d2a33'))
CONE_M = lathe([(0.86, 0), (0.6, 0.07), (0.25, 0.13), (0.001, 0.2)], 16, hexc('#3b4a57'))
CAP_M = icosphere(hexc('#c9d4dc'), 1, 1.0)
LIVING = gradient([(0, '#3a1f5c'), (1, '#8a4a8a')])


def note(fr, x, y, s, col, a):
    ov = fr.copy()
    cv2.ellipse(ov, (int(x), int(y)), (int(17 * s), int(12 * s)), -25, 0, 360, col, -1, L)
    cv2.line(ov, (int(x + 14 * s), int(y - 3 * s)), (int(x + 14 * s), int(y - 70 * s)), col, max(2, int(6 * s)), L)
    cv2.line(ov, (int(x + 14 * s), int(y - 70 * s)), (int(x + 38 * s), int(y - 48 * s)), col, max(2, int(6 * s)), L)
    cv2.addWeighted(ov, a, fr, 1 - a, 0, fr)


def s5(t, TM):
    fr = LIVING.copy(); motes(fr, t, 5, 40, (255, 210, 240), True, (2, 6))
    cam = push_cam((2.3, 2.6, 8.2), (0.0, 1.45, 0.0), ease(t / TM['dur']), 0.08)
    beat = 60 / 112; ph = (t % beat) / beat; thump = math.exp(-ph * 6)
    objs = list(TABLE)
    objs.append(obj(SPK_BODY, (0, 1.5, 0)))
    objs.append(obj(SPK_TRIM, (0, 0.06, 0))); objs.append(obj(SPK_TRIM, (0, 2.94, 0)))
    for cy, r in ((1.05, 0.72), (2.3, 0.4)):
        objs.append(obj(RIM, (0, cy, 0.6), (math.pi / 2, 0, 0), (r, 1, r)))
        sc = 1 + 0.9 * thump
        objs.append(obj(CONE_M, (0, cy, 0.66), (math.pi / 2, 0, 0), (r * 0.9, sc, r * 0.9)))
        objs.append(obj(CAP_M, (0, cy, 0.66 + 0.2 * sc - 0.05), (0, 0, 0), (r * 0.25, r * 0.25, 0.08)))
    render(fr, cam, objs)
    rng = random.Random(8); cols = [(255, 214, 80), (255, 150, 190), (140, 230, 255), (255, 255, 255)]
    for i in range(9):
        ph2 = (t * 0.32 + i / 9) % 1.0; side = -1 if i % 2 else 1
        x = 540 + side * (300 + rng.uniform(0, 140)) + 40 * math.sin(t * 2 + i)
        y = 1150 - ph2 * 850
        a = clamp(ph2 / 0.12) * clamp((1 - ph2) / 0.25)
        sz = rng.uniform(1.0, 1.5)
        if t > TM['caps'][1][1] - 0.5 and x > 520 and y < 900:      # keep notes clear of the chills close-up
            a *= clamp((TM['caps'][1][1] - 0.2 - t) / 0.3)
        note(fr, clamp(x, 70, 990), y, sz, cols[i % 4], a)
    tc = TM['caps'][1][1]
    if t > tc - 0.2: chills_inset(fr, t - tc + 0.2)
    header(fr, ST['label']); kinetic_captions(fr, t, TM); return fr


INSET_HAIRS = make_hairs(21, -1.6, 1.6, -1.6, 1.4, 0.95, phi0=0.3)
def chills_inset(fr, ti):
    """Round close-up of skin: hairs pop up and bumps rise with the music."""
    sub = gradient([(0, '#ffd0c4'), (1, '#fff0e6')])
    ks = stagger(ti, 0.45, INSET_HAIRS, 0.45)
    field, hf = skin_field(INSET_HAIRS, ks, -3.0, 3.0, -3.5, 2.6, 0.2, 0.3, 0.33, 7)
    cam = Cam((0.0, 3.6, 3.4), (0.0, 0.1, -0.2), fov=50)
    render(sub, cam, [obj(field, casts=False)] + hair_objs(INSET_HAIRS, ks, hf, 0.85, 0.035, math.radians(70), math.radians(10)))
    R0 = 190; sc = back(ti / 0.35); R = int(R0 * sc)
    if R < 4: return
    crop = sub[960 - 380:960 + 380, 540 - 380:540 + 380]
    img = cv2.resize(crop, (2 * R, 2 * R), interpolation=cv2.INTER_AREA)
    cx, cy = 790, 520
    mask = np.zeros((2 * R, 2 * R), np.uint8); cv2.circle(mask, (R, R), R - 2, 255, -1, L)
    x0, y0 = cx - R, cy - R
    roi = fr[y0:y0 + 2 * R, x0:x0 + 2 * R].astype(np.float32); m = (mask[..., None] / 255.0)
    fr[y0:y0 + 2 * R, x0:x0 + 2 * R] = (roi * (1 - m) + img * m).astype(np.uint8)
    cv2.circle(fr, (cx, cy), R, (255, 255, 255), 10, L)
    if ti > 0.6:
        a = clamp((ti - 0.6) / 0.3)
        paste(fr, text_layer('chills!', 54, (255, 214, 80), FB, stroke=6, scol=(60, 20, 50)), cx, cy + R + 50, a)


# ---------- s6: end card ----------
STAR = star4(hexc('#ffc2d6'), 1.0, 0.35)
def s6(t):
    fr = gradient([(0, '#3a1236'), (1, '#7a2f5e')]); motes(fr, t, 6, 50, (255, 210, 230), True, (2, 6))
    cam = Cam((0, 0, 6), (0, 0, 0))
    render(fr, cam, [obj(STAR, (0, 1.05, 0), (0.25, t * 2.2, 0), 0.85 * bounce(t / 0.6 + 0.12))], ambient=0.7, diffuse=0.45, shadows=False)
    pop(fr, text_layer('Follow', 70, (255, 255, 255), FB), 540, 920, t, 0.2)
    pop(fr, text_layer('WHYZZLE', 160, (255, 214, 140), FB, stroke=8, scol=(60, 20, 50)), 540, 1060, t, 0.4)
    pop(fr, text_layer('for something new every day.', 56, (255, 225, 240), FM), 540, 1190, t, 0.7)
    return fr


def build(TM):
    return [s0, lambda t: s1(t, TM[1]), lambda t: s2(t, TM[2]), lambda t: s3(t, TM[3]),
            lambda t: s4(t, TM[4]), lambda t: s5(t, TM[5]), s6]
