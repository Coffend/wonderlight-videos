import math, random, numpy as np, cv2
from lib import *
from lib3d import *
from lib import _hy
import lib3d

MOOD = 'upbeat'; MUSIC_VOL = 0.2
SAME_VIEW = {2}            # shot 2 continues shot 1's Sun + Moon view
SFX = [(1, 1, 'whoosh'), (4, 1, 'pop')]
SFX_VOL = 0.45
ST = SERIES['space']
ACC = hexc(ST['accent'])


def nrm(v):
    v = np.array(v, float); return v / np.linalg.norm(v)


def rend(fr, cam, objs, light, **kw):
    """render() with a chosen light direction (points TOWARD the light)."""
    lib3d.LIGHT = nrm(light)
    kw.setdefault('shadows', False)
    return render(fr, cam, objs, **kw)


# ---------- star field ----------
_rs = random.Random(5)
STARS = [(_rs.uniform(0, W), _rs.uniform(0, H), _rs.uniform(1.2, 3.4), _rs.uniform(0, 6.28)) for _ in range(170)]
def stars(fr, t, ymax=H, op=1.0):
    for x, y, r, ph in STARS:
        if y > ymax: continue
        k = 0.55 + 0.45 * math.sin(t * 2.2 + ph)
        c = tuple(int(lerp(90, 255, k * op)) for _ in range(3))
        cv2.circle(fr, (int(x), int(y)), max(1, int(r * (0.8 + 0.3 * k))), c, -1, L)

SPACE = gradient([(0, '#05040f'), (0.6, '#120c33'), (1, '#1d1446')])
NIGHT = gradient([(0, '#060a22'), (0.55, '#18235a'), (1, '#2d3f7e')])


# ---------- bodies ----------
def moon_mesh():
    m = icosphere((205, 205, 200), 4, 1.0).jitter(0.006, 3).orient()
    rng = np.random.default_rng(8)
    craters = [(nrm(rng.normal(size=3)), rng.uniform(0.12, 0.3), rng.uniform(0.72, 0.86)) for _ in range(14)]
    maria = [(nrm(v), r) for v, r in [((0.3, 0.4, 0.85), 0.45), ((-0.35, 0.2, 0.9), 0.35), ((0.1, -0.35, 0.93), 0.3)]]
    def col(p):
        d = nrm(p); c = 205.0
        for v, r in maria:
            if math.acos(clamp(float(d @ v), -1, 1)) < r: c = 160
        for v, r, k in craters:
            if math.acos(clamp(float(d @ v), -1, 1)) < r: c *= k
        return (c, c, c * 0.97)
    return m.paint(col)
MOON = moon_mesh()

def earth_mesh():
    m = icosphere(hexc('#2f7fe0'), 3, 1.0).orient()
    def col(p):
        d = nrm(p)
        n = math.sin(d[0] * 3.1 + 1.2) + math.sin(d[2] * 2.7 - 0.4) + 0.8 * math.sin(d[1] * 4.3 + d[0] * 2)
        if n > 0.9: return hexc('#4fbf5f') if n < 1.6 else hexc('#c9a35c')
        return hexc('#2f7fe0') if n < 0.3 else hexc('#3c95ee')
    return m.paint(col)
EARTH = earth_mesh()

def sun_mesh():
    m = icosphere((0, 0, 0), 2, 1.0)
    cols = [hexc('#ffb43a'), hexc('#ffd65a'), hexc('#ff9f2e')]
    m.c = np.array([cols[i % 3] for i in range(len(m.f))], np.float32); m.e[:] = True
    return m
SUN = sun_mesh()

def sun_glow(fr, cam, p, r, strength=0.7):
    s = cam.project(np.array([p], np.float32))[0]
    add_glow(fr, s[0], s[1], cam.f * r / s[2] * 0.75, (255, 170, 60), strength)


def callout(fr, txt, col, pt, lx, ly, a, size=50):
    if a <= 0: return
    img = text_layer(txt, size, col, FB, stroke=6, scol=(10, 10, 30))
    cx = clamp(lx, img.shape[1] / 2 + 30, W - img.shape[1] / 2 - 30)
    hw, hh = img.shape[1] / 2 + 10, img.shape[0] / 2 + 4
    dx, dy = pt[0] - cx, pt[1] - ly; k = min(hw / max(abs(dx), 1e-3), hh / max(abs(dy), 1e-3))
    st = (cx + dx * k, ly + dy * k)
    ov = fr.copy(); cv2.line(ov, (int(st[0]), int(st[1])), (int(pt[0]), int(pt[1])), col, 5, L)
    cv2.circle(ov, (int(pt[0]), int(pt[1])), 9, col, -1, L); cv2.addWeighted(ov, a, fr, 1 - a, 0, fr)
    paste(fr, img, cx, ly, a)
    return cx, img


# ---------- s0: night landscape with a crescent Moon ----------
def hgt(x, z):
    far = max(0.0, (-z - 9) / 22) ** 1.2
    return 0.06 * math.sin(x * 0.8) + 0.05 * math.cos(z * 0.9) + far * (3.2 + 1.6 * math.sin(x * 0.22 + 1) + 0.9 * math.sin(x * 0.51))
def land_col(p):
    if p[1] > 2.6: return hexc('#3a5f7a')
    if p[1] > 1.0: return hexc('#2c5a62')
    return hexc('#2f6b55') if int((p[0] + 40) * 1.3 + (p[2] + 40) * 0.7) % 2 else hexc('#2a6150')
LAND = grid(34, 26, 64, 44, hgt, land_col, seed=2)          # z from -35 to 9
PINES = [obj(tree(30 + i, s), (x, hgt(x, z) - 0.08, z), casts=False)
         for i, (x, z, s) in enumerate([(-2.6, 1.0, 1.25), (-3.6, -1.5, 1.1), (3.4, -0.5, 1.2), (-1.6, -4.5, 0.95), (4.6, -4.8, 1.0),
                                        (-5.5, -6.5, 1.1), (1.2, -7.0, 0.9), (6.5, -2.5, 1.15), (-4.2, 3.5, 1.3)])]
def cabin():
    walls = box(hexc('#9a6440'), 1.3, 0.85, 1.0)
    roof = xform(lathe([(0.95, 0), (0.001, 0.6)], 4, hexc('#b3473f')), (0, 0.425, 0), (0, math.pi / 4, 0), (1.0, 1, 0.8))
    win = box(hexc('#ffd36b'), 0.32, 0.28, 0.04); win.e[:] = True
    door = box(hexc('#5a3522'), 0.26, 0.5, 0.04)
    return merge(xform(walls, (0, 0.425, 0)), xform(roof, (0, 0.425, 0)), xform(win, (0.3, 0.5, 0.51)), xform(door, (-0.3, 0.25, 0.51)))
CABIN = cabin()
CAB_POS = (-2.6, hgt(-2.6, -9.0) - 0.08, -9.0)

def lunar_lit(mesh, rot, light, power=1.0):
    """Moon-like shading: the sunlit side is evenly bright (no limb darkening) with a crisp terminator;
    the night side keeps a faint earthshine. Returns a pre-rotated, self-lit copy."""
    m = xform(mesh, rot=rot); tri = m.v[m.f]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]); n /= np.linalg.norm(n, axis=1, keepdims=True)
    lam = n @ nrm(light); k = np.clip((lam + 0.04) / 0.22, 0, 1); k = k * k * (3 - 2 * k) * power
    m.c = mesh.c * (0.2 + 0.92 * k)[:, None] * np.array([[0.92, 0.95, 1.08]]) ** (1 - k)[:, None]
    m.e = np.ones(len(m.f), bool); return m

def moon_in_sky(fr, t, sx, sy, rpx, phi, glow=0.35):
    """Moon centred at screen (sx, sy), radius rpx; phi = phase angle (0 new, pi full; waxing = lit on the right)."""
    D = 10.0; f = (H / 2) / math.tan(math.radians(25)); r = rpx * D / f
    ox, oy = (sx - W / 2) * D / f, (H / 2 - sy) * D / f
    cam = Cam((-ox, -oy, D), (-ox, -oy, 0))
    lit = 0.5 - 0.5 * math.cos(phi)
    add_glow(fr, sx, sy, rpx * (0.55 + 0.5 * lit), (120, 140, 190), glow * (0.3 + 0.7 * lit))
    lm = lunar_lit(MOON, (0.1, 0.4 + t * 0.03, 0), (math.sin(phi), 0.08, -math.cos(phi)))
    rend(fr, cam, [obj(lm, (0, 0, 0), (0, 0, 0), r, casts=False)], (0, 1, 0))

def s0(t):
    fr = NIGHT.copy(); stars(fr, t, 1100)
    moon_in_sky(fr, t, 650, 560, 165, 0.4 * math.pi)
    k = ease(t / 3.2)
    cam = Cam((0, 1.7, lerp(10.0, 9.4, k)), (0, 3.1, -10), fov=50)
    fr[1150:] = hexc('#1f4a40')                               # backstop under the near ground
    rend(fr, cam, [obj(LAND, casts=False), obj(CABIN, CAB_POS, (0, -0.35, 0))] + PINES, (0.6, 0.7, 0.4),
         ambient=0.42, diffuse=0.35, fog=((40, 60, 110), 12, 45))
    header(fr, ST['label'], clamp(t / 0.3))
    pop(fr, text_layer('Why does the Moon', 72, (255, 255, 255), FB, stroke=8, scol=(15, 20, 50), maxw=1040), 540, 1330, t, 0.3)
    pop(fr, text_layer('CHANGE SHAPE?', 140, (255, 226, 140), FB, stroke=12, scol=(40, 30, 90), maxw=1060), 540, 1505, t, 0.8, 0.45)
    return fr


# ---------- s1 / s2: Sun lights one half of the Moon ----------
CAM12 = Cam((0, 0, 14), (0, 0, 0), fov=50)
SUN_P, SUN_R = np.array((-1.7, 2.75, 0.0)), 1.0
MOON_P, MOON_R = np.array((1.2, -0.85, 0.0)), 1.3
TOWARD_SUN = nrm(SUN_P - MOON_P)

def sun_moon(fr, t, sun_on, spin=0.0):
    fr[:] = SPACE; stars(fr, t)
    objs = []
    if sun_on > 0.01:
        sun_glow(fr, CAM12, SUN_P, SUN_R * 1.3 * sun_on, 0.75 * min(1, sun_on))
        objs.append(obj(SUN, tuple(SUN_P), (0, t * 0.4, 0), SUN_R * sun_on, casts=False))
    lm = lunar_lit(MOON, (0.15, 0.5 + spin, 0), TOWARD_SUN, min(1.0, sun_on))
    rend(fr, CAM12, objs + [obj(lm, tuple(MOON_P), (0, 0, 0), MOON_R, casts=False)], TOWARD_SUN)

def scr(cam, p): return cam.project(np.array([p], np.float32))[0]

def s1(t, TM):
    fr = SPACE.copy(); t1 = TM['caps'][0][1] + TM['caps'][0][2] * 0.7
    on = max(0.0, bounce((t - t1) / 0.7)) if t > t1 else 0.0
    sun_moon(fr, t, on, spin=t * 0.25)
    if t > t1 + 0.4:                                          # rays of sunlight travelling to the Moon
        a = clamp((t - t1 - 0.4) / 0.3); perp = np.array((-TOWARD_SUN[1], TOWARD_SUN[0], 0))
        for k, off in enumerate((-0.55, 0.0, 0.55)):
            p0 = SUN_P - TOWARD_SUN * 1.12 + perp * off * 0.8
            p1 = MOON_P + TOWARD_SUN * (MOON_R * (0.97 if off == 0 else 0.86)) + perp * off * 0.9
            s0_, s1_ = scr(CAM12, p0), scr(CAM12, p1)
            for j in range(4):
                u = ((t - t1) * 0.9 + j / 4 + k * 0.13) % 1.0; u2 = min(1.0, u + 0.12)
                q0 = s0_[:2] + (s1_[:2] - s0_[:2]) * u; q1 = s0_[:2] + (s1_[:2] - s0_[:2]) * u2
                ov = fr.copy(); cv2.line(ov, tuple(q0.astype(int)), tuple(q1.astype(int)), (255, 222, 120), 9, L)
                cv2.addWeighted(ov, a * 0.9, fr, 1 - a * 0.9, 0, fr)
    header(fr, ST['label']); kinetic_captions(fr, t, TM); return fr

def s2(t, TM):
    fr = SPACE.copy(); sun_moon(fr, t + 6, 1.0, spin=(t + TM1_DUR[0]) * 0.25)
    m = scr(CAM12, MOON_P); rp = CAM12.f * MOON_R / m[2]
    d2 = np.array((TOWARD_SUN[0], -TOWARD_SUN[1]))          # screen-space direction to the Sun
    lit_pt = m[:2] + d2 * rp * 0.55; dark_pt = m[:2] - d2 * rp * 0.55
    callout(fr, 'always lit', (255, 222, 120), lit_pt, 230, 960, clamp((t - 0.3) / 0.3))
    callout(fr, 'dark', (170, 185, 255), dark_pt, 900, 1310, clamp((t - TM['caps'][1][1]) / 0.3))
    header(fr, ST['label']); kinetic_captions(fr, t, TM); return fr


# ---------- s3 / s5: orbit seen from above (Sun at the top) ----------
E_R, M_R, ORB = 0.62, 0.24, 2.3
SUN3 = np.array((0.0, 0.0, -6.5)); SUN3_R = 1.25
def orbit_cam(push=0.0):
    tgt = (0, 0, -0.4)
    return Cam(orbit(tgt, lerp(17.1, 16.5, push), 0, 50), tgt, fov=50)

def moon_at(a): return np.array((ORB * math.sin(a), 0.0, ORB * math.cos(a)))

def orbit_scene(fr, t, cam, ang, shadow=0.0):
    fr[:] = SPACE; stars(fr, t)
    sun_glow(fr, cam, SUN3, SUN3_R * 1.4, 0.7)
    ov = fr.copy()
    for k in (-1.5, -0.5, 0.5, 1.5):                          # dashed rays of sunlight heading down to Earth
        z0, z1 = SUN3[2] + SUN3_R + 0.3, -E_R - 0.25
        for j in range(5):
            u = ((t * 0.6 + j / 5 + abs(k) * 0.1) % 1.0); za = lerp(z0, z1, u); zb = min(z1, za + 0.55)
            q0, q1 = scr(cam, (k * 0.7, 0, za)), scr(cam, (k * 0.7, 0, zb))
            cv2.line(ov, (int(q0[0]), int(q0[1])), (int(q1[0]), int(q1[1])), (255, 222, 120), 7, L)
    cv2.addWeighted(ov, 0.55, fr, 0.45, 0, fr)
    if shadow > 0:                                            # Earth's shadow points away from the Sun
        pts = [scr(cam, (sx * E_R * w, 0, z)) for sx, w, z in [(-1, 1, 0), (-1, 0.8, 3.3), (1, 0.8, 3.3), (1, 1, 0)]]
        ov = fr.copy(); cv2.fillPoly(ov, [np.array([p[:2] for p in pts], np.int32)], (0, 0, 0), L)
        cv2.addWeighted(ov, 0.55 * shadow, fr, 1 - 0.55 * shadow, 0, fr)
    ring = np.array([scr(cam, moon_at(a))[:2] for a in np.linspace(0, 2 * math.pi, 90, endpoint=False)], np.int32)
    for i in range(0, 90, 2): cv2.line(fr, tuple(ring[i]), tuple(ring[(i + 1) % 90]), (150, 150, 210), 4, L)
    mp = moon_at(ang)
    rend(fr, cam, [obj(SUN, tuple(SUN3), (0, t * 0.4, 0), SUN3_R, casts=False),
                   obj(EARTH, (0, 0, 0), (0.4, t * 0.6, 0), E_R, casts=False),
                   obj(lunar_lit(MOON, (0, 0, 0), (0, 0.75, -1)), tuple(mp), (0, 0, 0), M_R, casts=False)],
         (0, 0.75, -1), ambient=0.2, diffuse=0.95)
    return mp

def s3(t, TM):
    fr = SPACE.copy(); cam = orbit_cam(ease(t / TM['dur']))
    mp = orbit_scene(fr, t, cam, math.pi * 0.25 + 0.55 * t)
    e, m, s = scr(cam, (0, 0, 0)), scr(cam, mp), scr(cam, SUN3)
    a = clamp((t - 0.3) / 0.3)
    callout(fr, 'Earth', (140, 200, 255), (e[0] - 80, e[1] + 10), 330, e[1] + 70, a, 46)
    callout(fr, 'Moon', (230, 230, 230), (m[0], m[1]), m[0] + 120, m[1] + 80, clamp((t - 0.6) / 0.3), 46)
    callout(fr, 'Sun', (255, 214, 120), (s[0] + 120, s[1] + 40), 880, 470, clamp((t - 0.9) / 0.3), 46)
    header(fr, ST['label']); kinetic_captions(fr, t, TM); return fr


# ---------- s4: the phases, seen from Earth ----------
def s4_phi(t, TM):
    c2 = TM['caps'][1][1]; d2 = TM['caps'][1][2]
    if t < c2: return lerp(0.1, 0.2, t / c2) * math.pi
    u = (t - c2) / d2                                         # 'a thin crescent, a half, then a big, bright full Moon!'
    return float(np.interp(u, [0, 0.28, 0.42, 0.52, 0.85], [0.2, 0.3, 0.5, 0.56, 1.0])) * math.pi

def s4(t, TM):
    fr = NIGHT.copy(); stars(fr, t, 1200)
    phi = s4_phi(t, TM)
    moon_in_sky(fr, t, 540, 690, 270, phi, glow=0.55)
    hills(fr, (10, 16, 36), with_person=False)
    person(fr, (10, 16, 36), 380, int(_hy(380)) + 3, 1.05)
    header(fr, ST['label']); kinetic_captions(fr, t, TM); return fr


# ---------- s5: not Earth's shadow; the cycle repeats ----------
def s5(t, TM):
    fr = SPACE.copy(); cam = orbit_cam(1.0)
    c2 = TM['caps'][1][1]
    sh = clamp(t / 0.4) * (1 - clamp((t - c2 + 0.3) / 0.4))
    ang = math.pi + (0 if t < c2 else 2 * math.pi * ease((t - c2) / (TM['dur'] - c2 - 0.3)))
    orbit_scene(fr, t, cam, ang, sh)
    if sh > 0:
        p = scr(cam, (-0.2, 0, 2.8))
        r = callout(fr, "Earth's shadow", (245, 245, 255), (p[0], p[1]), 300, 1300, sh, 54)
        if r and t > 1.0:
            cx, img = r; w = img.shape[1] * clamp((t - 1.0) / 0.25)
            ov = fr.copy(); cv2.line(ov, (int(cx - img.shape[1] / 2 + 10), 1300), (int(cx - img.shape[1] / 2 + 10 + w - 20), 1300), (255, 70, 85), 6, L)
            cv2.addWeighted(ov, sh, fr, 1 - sh, 0, fr)
    if t > c2:
        days = 29.5 * ease((t - c2) / (TM['dur'] - c2 - 0.3))
        pop(fr, text_layer(f'Day {days:.1f}' if days < 29.45 else 'Day 29.5', 64, (255, 226, 140), FB, stroke=7, scol=(30, 20, 60)), 220, 300, t, c2)
    header(fr, ST['label']); kinetic_captions(fr, t, TM); return fr


# ---------- s6: end card ----------
STAR = star4(hexc('#ffd88a'), 1.0, 0.35)
def s6(t):
    fr = gradient([(0, '#0c0a2c'), (1, '#2a1f66')]); stars(fr, t)
    cam = Cam((0, 0, 6), (0, 0, 0))
    a = t * 1.6
    rend(fr, cam, [obj(STAR, (0, 1.05, 0), (0.25, t * 2.2, 0), 0.8 * bounce(t / 0.6)),
                   obj(MOON, (1.25 * math.cos(a), 1.05 + 0.6 * math.sin(a), 1.25 * math.sin(a)), (0, 0, 0), 0.22 * ease(t / 0.5))],
         (-0.45, 0.8, 0.4), ambient=0.7, diffuse=0.45)
    pop(fr, text_layer('Follow', 70, (255, 255, 255), FB), 540, 920, t, 0.2)
    pop(fr, text_layer('WHYZZLE', 160, (255, 214, 140), FB, stroke=8, scol=(30, 20, 60)), 540, 1060, t, 0.4)
    pop(fr, text_layer('for something new every day.', 56, (220, 220, 255), FM), 540, 1190, t, 0.7)
    return fr


TM1_DUR = [5.5]
def build(TM):
    TM1_DUR[0] = TM[1]['dur']
    return [s0, lambda t: s1(t, TM[1]), lambda t: s2(t, TM[2]), lambda t: s3(t, TM[3]),
            lambda t: s4(t, TM[4]), lambda t: s5(t, TM[5]), s6]
