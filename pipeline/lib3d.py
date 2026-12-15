"""Tiny low-poly 3D renderer for Whyzzle Shorts (flat shading, painter's algorithm, cv2 fills).

World: y is up. Units are arbitrary (a volcano is ~3 wide). Build meshes with the helpers,
place them with obj(...), then render(fr, cam, objs).
"""
import math, random
import numpy as np, cv2

W, H = 1080, 1920
L = cv2.LINE_AA
LIGHT = np.array([-0.45, 0.8, 0.4]); LIGHT = LIGHT / np.linalg.norm(LIGHT)


def hexc(h):
    h = h.lstrip('#'); return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


class Mesh:
    def __init__(self, v, f, colors, emissive=None):
        self.v = np.asarray(v, np.float32)
        self.f = np.asarray(f, np.int32)
        c = np.asarray(colors, np.float32)
        self.c = np.repeat(c[None], len(self.f), 0) if c.ndim == 1 else c
        self.e = np.zeros(len(self.f), bool) if emissive is None else np.asarray(emissive, bool)

    def orient(self, up=False):
        """Make faces wind outward (convex meshes) or upward (heightfields)."""
        cen = self.v.mean(0)
        for i, (a, b, c) in enumerate(self.f):
            n = np.cross(self.v[b] - self.v[a], self.v[c] - self.v[a])
            ref = np.array([0, 1, 0]) if up else (self.v[[a, b, c]].mean(0) - cen)
            if np.dot(n, ref) < 0: self.f[i] = (a, c, b)
        return self

    def jitter(self, amt, seed=0):
        rng = np.random.default_rng(seed); self.v = self.v + rng.uniform(-amt, amt, self.v.shape).astype(np.float32); return self

    def paint(self, fn):
        """fn(face_centroid xyz) -> rgb; recolor faces."""
        cen = self.v[self.f].mean(1); self.c = np.array([fn(p) for p in cen], np.float32); return self


def merge(*ms):
    v, f, c, e, off = [], [], [], [], 0
    for m in ms:
        v.append(m.v); f.append(m.f + off); c.append(m.c); e.append(m.e); off += len(m.v)
    return Mesh(np.concatenate(v), np.concatenate(f), np.concatenate(c), np.concatenate(e))


def xform(m, pos=(0, 0, 0), rot=(0, 0, 0), scale=1.0):
    out = Mesh(m.v.copy(), m.f.copy(), m.c.copy(), m.e.copy()); out.v = _apply(out.v, pos, rot, scale); return out


def _rot(rx, ry, rz):
    cx, sx, cy, sy, cz, sz = math.cos(rx), math.sin(rx), math.cos(ry), math.sin(ry), math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]]); Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]]); return Ry @ Rx @ Rz


def _apply(v, pos, rot, scale):
    s = np.array(scale if np.ndim(scale) else (scale,) * 3, np.float32)
    return (v * s) @ _rot(*rot).T.astype(np.float32) + np.array(pos, np.float32)


# ---------- primitives ----------
def icosphere(color, sub=1, r=1.0):
    t = (1 + 5 ** 0.5) / 2
    v = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t), (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    f = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
         (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    v = [np.array(p) / np.linalg.norm(p) for p in v]
    for _ in range(sub):
        cache, nf = {}, []
        def mid(a, b):
            k = (min(a, b), max(a, b))
            if k not in cache:
                p = v[a] + v[b]; v.append(p / np.linalg.norm(p)); cache[k] = len(v) - 1
            return cache[k]
        for a, b, c in f:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a); nf += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        f = nf
    return Mesh(np.array(v) * r, f, color).orient()


def rock(color, seed=0, r=1.0, sub=0, amt=0.25):
    return icosphere(color, sub, r).jitter(amt * r, seed).orient()


def box(color, w=1, h=1, d=1):
    x, y, z = w / 2, h / 2, d / 2
    v = [(-x, -y, -z), (x, -y, -z), (x, y, -z), (-x, y, -z), (-x, -y, z), (x, -y, z), (x, y, z), (-x, y, z)]
    f = [(0, 1, 2), (0, 2, 3), (4, 6, 5), (4, 7, 6), (0, 4, 5), (0, 5, 1), (3, 2, 6), (3, 6, 7), (0, 3, 7), (0, 7, 4), (1, 5, 6), (1, 6, 2)]
    return Mesh(v, f, color).orient()


def lathe(profile, n, color, seed=None, amt=0.0, cap_bottom=True, cap_top=True):
    """profile: [(radius, y), ...] bottom→top. Returns a faceted solid of revolution."""
    v, f = [], []
    for r, y in profile:
        for i in range(n):
            a = 2 * math.pi * i / n; v.append((r * math.cos(a), y, r * math.sin(a)))
    for k in range(len(profile) - 1):
        for i in range(n):
            a, b = k * n + i, k * n + (i + 1) % n; c, d = a + n, b + n
            f += [(a, b, d), (a, d, c)]
    if cap_bottom:
        v.append((0, profile[0][1], 0)); ci = len(v) - 1; f += [(ci, (i + 1) % n, i) for i in range(n)]
    if cap_top:
        v.append((0, profile[-1][1], 0)); ci = len(v) - 1; base = (len(profile) - 1) * n
        f += [(ci, base + i, base + (i + 1) % n) for i in range(n)]
    m = Mesh(v, f, color)
    if seed is not None and amt: m.jitter(amt, seed)
    return m.orient()


def cone(color, r=1, h=2, n=8): return lathe([(r, 0), (0.001, h)], n, color, cap_top=False)
def cylinder(color, r=1, h=1, n=8): return lathe([(r, 0), (r, h)], n, color)


def tree(seed=0, s=1.0):
    rng = random.Random(seed)
    trunk = cylinder(hexc('#7a4b2a'), 0.08, 0.35, 6)
    g = hexc(rng.choice(['#3fae5a', '#2f9a4f', '#58c46a']))
    top = lathe([(0.42, 0.3), (0.3, 0.65), (0.001, 1.15)], 7, g, seed, 0.04)
    return xform(merge(trunk, top), scale=s)


def grid(nx, nz, size_x, size_z, height_fn, color_fn, seed=0):
    rng = np.random.default_rng(seed); v, f = [], []
    for j in range(nz + 1):
        for i in range(nx + 1):
            x = (i / nx - 0.5) * size_x + rng.uniform(-0.3, 0.3) * size_x / nx
            z = (j / nz - 0.5) * size_z + rng.uniform(-0.3, 0.3) * size_z / nz
            v.append((x, height_fn(x, z), z))
    for j in range(nz):
        for i in range(nx):
            a = j * (nx + 1) + i; b, c, d = a + 1, a + nx + 1, a + nx + 2
            f += [(a, c, b), (b, c, d)]
    m = Mesh(v, f, (0, 0, 0)).orient(up=True)
    return m.paint(color_fn)


def star4(color, r=1.0, depth=0.35):
    """Chunky 3D four-point sparkle (the Whyzzle logo)."""
    pts = []
    for k in range(8):
        a = k * math.pi / 4 + math.pi / 2; rr = r if k % 2 == 0 else r * 0.28
        pts.append((rr * math.cos(a), rr * math.sin(a), 0))
    v = pts + [(0, 0, depth), (0, 0, -depth)]; f = []
    for k in range(8):
        f += [(8, k, (k + 1) % 8), (9, (k + 1) % 8, k)]
    return Mesh(v, f, color).orient()


# ---------- camera + render ----------
class Cam:
    def __init__(self, eye, target, fov=50, up=(0, 1, 0), shake=0.0, seed=0):
        e, t = np.array(eye, np.float32), np.array(target, np.float32)
        if shake:
            rng = np.random.default_rng(seed); t = t + rng.normal(0, shake, 3).astype(np.float32)
        fw = t - e; fw /= np.linalg.norm(fw)
        rt = np.cross(fw, up); rt /= np.linalg.norm(rt); u = np.cross(rt, fw)
        self.e, self.fw, self.rt, self.u = e, fw, rt, u
        self.f = (H / 2) / math.tan(math.radians(fov) / 2)

    def project(self, p):
        d = p - self.e; x, y, z = d @ self.rt, d @ self.u, d @ self.fw
        return np.stack([W / 2 + self.f * x / np.maximum(z, 1e-3), H / 2 - self.f * y / np.maximum(z, 1e-3), z], -1)


def orbit(target, dist, yaw, pitch):
    """Eye position orbiting target. yaw/pitch in degrees."""
    y, p = math.radians(yaw), math.radians(pitch)
    return (target[0] + dist * math.cos(p) * math.sin(y), target[1] + dist * math.sin(p), target[2] + dist * math.cos(p) * math.cos(y))


import ctypes, os, hashlib, subprocess as _sp
_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.join(_HERE, 'raster.c')
_SO = '/tmp/whyzzle_raster_%s.so' % hashlib.md5(open(_SRC, 'rb').read()).hexdigest()[:8]
if not os.path.exists(_SO):
    _sp.run(['gcc', '-O3', '-march=native', '-ffast-math', '-shared', '-fPIC', _SRC, '-o', _SO], check=True)
_lib = ctypes.CDLL(_SO)
_vp, _i, _f = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
_lib.shadow_depth.argtypes = [_vp, _i, _vp, _i]
_lib.raster.argtypes = [_vp, _vp, _i, _i, _vp, _vp, _vp, _vp, _i, _vp, _i, _f]
SS = 2          # supersampling factor (anti-aliasing)
SMAP = 2048     # shadow map resolution
_D = -LIGHT; _RL = np.cross(_D, [0, 1, 0]); _RL /= np.linalg.norm(_RL); _UL = np.cross(_RL, _D)


def obj(mesh, pos=(0, 0, 0), rot=(0, 0, 0), scale=1.0, casts=True):
    """Place a mesh. casts=False for big receivers like the sea (keeps shadows sharp)."""
    return (mesh, pos, rot, scale, casts)


def render(fr, cam, objs, ambient=0.55, diffuse=0.6, fog=None, shadows=True, shadow_strength=0.55):
    """Draw objects onto fr in place: depth buffer (no clipping), soft shadow-mapped shadows,
    2x supersampled anti-aliasing. fog=(rgb, near, far) optional."""
    P, LP, CL, CS, Z, CAST = [], [], [], [], [], []
    for o in objs:
        mesh, pos, rot, scale = o[:4]; casts = o[4] if len(o) > 4 else True
        v = _apply(mesh.v, pos, rot, scale); tri = v[mesh.f]
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
        if casts: CAST.append(tri)
        vis = np.einsum('ij,ij->i', n, cam.e - tri[:, 0]) > 0
        pr = cam.project(tri.reshape(-1, 3)).reshape(-1, 3, 3)
        vis &= (pr[:, :, 2] > 0.05).all(1)
        if not vis.any(): continue
        lam = np.clip(n @ LIGHT, 0, 1)[:, None]
        amb = ambient * (0.82 + 0.18 * n[:, 1:2])           # sky light from above
        lit = mesh.c * (amb + diffuse * lam)
        shd = mesh.c * amb * (1 - shadow_strength * 0.45) + np.array([4, 6, 18])  # cool, soft shadow tint
        e = mesh.e[:, None]
        lit = np.where(e, mesh.c, lit); shd = np.where(e, mesh.c, shd)
        P.append(pr[vis]); LP.append(tri[vis]); CL.append(lit[vis]); CS.append(shd[vis]); Z.append(pr[vis, :, 2].mean(1))
    if not P: return fr
    P, LP, CL, CS, Z = map(np.concatenate, (P, LP, CL, CS, Z))
    if fog is not None:
        fc, fn, ff = fog; k = np.clip((Z - fn) / (ff - fn), 0, 1)[:, None] * 0.85; fc = np.array(fc, np.float32)
        CL = CL * (1 - k) + fc * k; CS = CS * (1 - k) + fc * k
    ok = np.abs(P[:, :, :2]).max((1, 2)) < 20000
    P, LP, CL, CS = P[ok], LP[ok], CL[ok], CS[ok]

    def to_light(t):
        return np.stack([t @ _RL, t @ _UL, t @ _D], -1)
    smap_ptr, bias = None, 0.0
    lp = np.zeros((len(P), 3, 3), np.float32)
    if shadows and CAST:
        ct = to_light(np.concatenate(CAST))
        lo, hi = ct[..., :2].reshape(-1, 2).min(0), ct[..., :2].reshape(-1, 2).max(0)
        span = float(max(hi - lo).max() * 1.04 + 1e-3); lo = lo - span * 0.02
        scale_ = SMAP / span
        ct[..., :2] = (ct[..., :2] - lo) * scale_
        smap = np.full((SMAP, SMAP), 1e9, np.float32)
        ctf = np.ascontiguousarray(ct.reshape(-1, 9).astype(np.float32))
        _lib.shadow_depth(smap.ctypes.data, SMAP, ctf.ctypes.data, len(ctf))
        lp = to_light(LP); lp[..., :2] = (lp[..., :2] - lo) * scale_
        smap_ptr, bias = smap, span * 0.004
    tris = P.astype(np.float32).copy(); tris[:, :, :2] *= SS
    tris = np.ascontiguousarray(tris.reshape(-1, 9))
    lpf = np.ascontiguousarray(lp.reshape(-1, 9).astype(np.float32))
    cl = np.ascontiguousarray(np.clip(CL, 0, 255).astype(np.uint8)); cs = np.ascontiguousarray(np.clip(CS, 0, 255).astype(np.uint8))
    Hs, Ws = H * SS, W * SS
    buf = np.zeros((Hs, Ws, 4), np.uint8); izb = np.zeros((Hs, Ws), np.float32)
    _lib.raster(buf.ctypes.data, izb.ctypes.data, Ws, Hs, tris.ctypes.data, lpf.ctypes.data, cl.ctypes.data, cs.ctypes.data,
                len(tris), smap_ptr.ctypes.data if smap_ptr is not None else None, SMAP, bias)
    small = cv2.resize(buf, (W, H), interpolation=cv2.INTER_AREA)
    m = small[:, :, 3] > 0
    if m.any():
        af = small[m][:, 3:4].astype(np.float32) / 255
        fr[m] = (fr[m].astype(np.float32) * (1 - af) + small[m][:, :3].astype(np.float32)).clip(0, 255).astype(np.uint8)
    return fr


def shadow(fr, cam, x, z, r, y=0.0, strength=0.35):
    """Soft dark blob on the ground under an object."""
    pts = np.array([[x + r * math.cos(a), y + 0.01, z + r * 0.8 * math.sin(a)] for a in np.linspace(0, 2 * math.pi, 24)], np.float32)
    pr = cam.project(pts)
    if (pr[:, 2] < 0.05).any(): return
    ov = fr.copy(); cv2.fillPoly(ov, [np.round(pr[:, :2]).astype(np.int32)], (0, 0, 0), L)
    cv2.addWeighted(ov, strength, fr, 1 - strength, 0, fr)


def glow_at(fr, cam, p, radius_px, col, strength=0.8):
    """Additive glow sprite at a 3D point (for lava, sparks, suns)."""
    from lib import add_glow
    s = cam.project(np.array([p], np.float32))[0]
    if s[2] > 0.05: add_glow(fr, s[0], s[1], radius_px / max(s[2], 0.3) * 3, col, strength)


# ---------- scenery kit (use these to fill backgrounds) ----------
def cloud(seed=0, s=1.0):
    rng = random.Random(seed); parts = []
    for i in range(5):
        r = rng.uniform(0.55, 1.0) * (1.25 if i == 2 else 1)
        parts.append(xform(icosphere((250, 252, 255), 1, r).jitter(0.08, seed + i), (i * 0.8 - 1.6, rng.uniform(-0.1, 0.35), rng.uniform(-0.3, 0.3))))
    return xform(merge(*parts), scale=(s, s * 0.7, s * 0.8))


def palm(seed=0, s=1.0):
    rng = random.Random(seed); segs = []; x = 0.0
    for i in range(5):
        x += 0.06 * (i + 1) * 0.6
        segs.append(xform(cylinder(hexc('#9b6a3e') if i % 2 else hexc('#86592f'), 0.09 - i * 0.008, 0.36, 6), (x, i * 0.34, 0), (0, 0, -0.08 * i)))
    top = (x + 0.1, 1.75, 0); leaves = []
    for k in range(7):
        a = k * 2 * math.pi / 7 + rng.uniform(-0.2, 0.2)
        leaf = lathe([(0.001, 0), (0.16, 0.25), (0.001, 1.05)], 4, hexc(rng.choice(['#3fae5a', '#2f9a4f', '#4cc067'])))
        leaves.append(xform(leaf, top, (1.25, a, 0), (1, 1, 0.35)))
    return xform(merge(*segs, *leaves, xform(icosphere(hexc('#6b4a2b'), 0, 0.09), (top[0], 1.68, 0.08))), scale=s)


def bush(seed=0, s=1.0):
    rng = random.Random(seed); g = hexc(rng.choice(['#4cbf62', '#3aa957', '#5fcf6f']))
    return xform(merge(*[xform(rock(g, seed + i, 0.28, 1, 0.06), (i * 0.22 - 0.22, 0.12, rng.uniform(-0.1, 0.1))) for i in range(3)]), scale=s)


def far_island(seed=0, s=1.0, color='#6fbf7d'):
    m = lathe([(2.4, -0.2), (1.6, 0.5), (0.7, 1.2), (0.25, 1.45)], 9, hexc(color), seed, 0.12)
    return xform(m, scale=s)


def birds_2d(fr, t, seed=0, n=4, y0=420, col=(40, 50, 70)):
    """Little flapping birds crossing the sky (2D, drawn after 3D)."""
    rng = random.Random(seed)
    for i in range(n):
        sp = rng.uniform(60, 110); x = (rng.uniform(-200, 1100) + t * sp) % 1400 - 160
        y = y0 + rng.uniform(-120, 120) + 12 * math.sin(t * 1.5 + i)
        w = rng.uniform(16, 26); flap = math.sin(t * 9 + i * 1.3) * 0.7
        p = np.array([[x - w, y - w * flap * 0.6], [x - w * 0.4, y - w * 0.15], [x, y + 2], [x + w * 0.4, y - w * 0.15], [x + w, y - w * flap * 0.6]], np.int32)
        cv2.polylines(fr, [p], False, col, 4, L)


def sun_sky(top='#4fb6f2', mid='#a9dcf7', bottom='#eef9ff', sun=(820, 360), sun_col=(255, 236, 190)):
    from lib import gradient, add_glow
    fr = gradient([(0, top), (0.55, mid), (1, bottom)])
    add_glow(fr, sun[0], sun[1], 160, sun_col, 0.55)
    cv2.circle(fr, sun, 70, (255, 248, 225), -1, L)
    return fr


def motes(fr, t, seed=0, n=40, col=(255, 200, 120), up=True, size=(3, 8)):
    """Floating glowing specks (embers/dust/bubbles) for depth in studio-style backgrounds."""
    rng = random.Random(seed)
    for i in range(n):
        x = rng.uniform(0, W); sp = rng.uniform(20, 70); r = rng.uniform(*size)
        y = (rng.uniform(0, H) - (t * sp if up else -t * sp)) % H
        x += 20 * math.sin(t * 0.8 + i)
        rr = max(1, int(r * (0.75 + 0.25 * math.sin(t * 2 + i))))
        if sum(col) < 600: cv2.circle(fr, (int(x), int(y)), rr * 2, tuple(int(c * 0.35) for c in col), -1, L)
        cv2.circle(fr, (int(x), int(y)), rr, col, -1, L)


# ---------- soft effects (smoke, steam, ash) ----------
_PUFF = None
def puff(fr, cam, p, r, col=(240, 240, 245), alpha=0.8):
    """Soft, semi-transparent round puff at 3D point p with world radius r (smoke/steam/ash)."""
    global _PUFF
    if _PUFF is None:
        yy, xx = np.mgrid[-64:64, -64:64].astype(np.float32) / 64
        d = np.sqrt(xx ** 2 + yy ** 2); _PUFF = np.clip(1 - d, 0, 1) ** 1.6
    s = cam.project(np.array([p], np.float32))[0]
    if s[2] < 0.1 or alpha <= 0.01: return
    rp = int(cam.f * r / s[2] * 1.25)
    if rp < 2: return
    spr = cv2.resize(_PUFF, (2 * rp, 2 * rp))
    x0, y0 = int(s[0]) - rp, int(s[1]) - rp
    xa, ya, xb, yb = max(0, x0), max(0, y0), min(W, x0 + 2 * rp), min(H, y0 + 2 * rp)
    if xa >= xb or ya >= yb: return
    a = spr[ya - y0:yb - y0, xa - x0:xb - x0][..., None] * alpha
    roi = fr[ya:yb, xa:xb].astype(np.float32)
    fr[ya:yb, xa:xb] = (roi * (1 - a) + np.array(col, np.float32) * a).astype(np.uint8)


def smoke_column(fr, cam, base, t, rate=3.0, life=2.2, rise=1.1, grow=0.5, r0=0.25, col=(235, 235, 240), alpha=0.75,
                 drift=(0.25, 0, 0), seed=0, max_y=None):
    """Continuous stream of puffs from base: each puff rises, grows and fades. Draw back-to-front."""
    rng = random.Random(seed); out = []
    k0 = int((t - life) * rate) - 1
    for k in range(max(0, k0), int(t * rate) + 1):
        born = k / rate; age = t - born
        if age < 0 or age > life: continue
        rng.seed(seed * 1000 + k); u = age / life
        p = (base[0] + drift[0] * age + rng.uniform(-0.15, 0.15), base[1] + rise * age * (1 + 0.3 * rng.random()),
             base[2] + drift[2] * age + rng.uniform(-0.15, 0.15))
        if max_y is not None and p[1] > max_y: continue
        out.append((p, r0 + grow * age, alpha * min(1, age / 0.25) * (1 - u) ** 1.3))
    out.sort(key=lambda q: -cam.project(np.array([q[0]], np.float32))[0][2])
    for p, r, a in out: puff(fr, cam, p, r, col, a)
