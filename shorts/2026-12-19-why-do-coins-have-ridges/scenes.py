import math, random, numpy as np, cv2
from lib import *
from lib3d import *

MOOD = 'upbeat'; MUSIC_VOL = 0.2
SAME_VIEW = set()
SFX = [(3, 1, 'pop'), (4, 1, 'pop')]
SFX_VOL = 0.5
ST = SERIES['money']

SILVER, SILVER2 = hexc('#c9d2dd'), hexc('#e8edf3')
GOLD, GOLD2 = hexc('#f2be45'), hexc('#ffd977')
COPPER, COPPER2 = hexc('#c8743a'), hexc('#e39a62')
NICKEL, NICKEL2 = hexc('#aeb4bb'), hexc('#c9ced4')
FRESH = hexc('#eef2f6')


# ---------- coins: axis = y, centred (y from -h/2 to h/2) ----------
def coin_mesh(r, h, col, face, ridges=0, clip=None, emblem='star', seed=0):
    """Reeded (ridges>0) or smooth coin. clip=(theta0, d): edge shaved flat along a chord."""
    n = ridges * 2 if ridges else 64
    rad = []
    for i in range(n):
        a = 2 * math.pi * i / n
        ri = r * (1.0 if (not ridges or i % 2 == 0) else 0.962)
        if clip is not None:
            pr = math.cos(a - clip[0])
            if pr > 0 and r * pr > clip[1]: ri = min(r * 0.97, clip[1] / pr)
        rad.append(ri)
    v, f = [], []
    for y in (-h / 2, h / 2):
        for i in range(n):
            a = 2 * math.pi * i / n; v.append((rad[i] * math.cos(a), y, rad[i] * math.sin(a)))
    for i in range(n):
        a, b = i, (i + 1) % n; f += [(a, b, b + n), (a, b + n, a + n)]
    v.append((0, -h / 2, 0)); cb = len(v) - 1; v.append((0, h / 2, 0)); ct = len(v) - 1
    f += [(cb, (i + 1) % n, i) for i in range(n)] + [(ct, n + i, n + (i + 1) % n) for i in range(n)]
    body = Mesh(v, f, col).orient()
    if clip is not None:   # freshly scraped metal is brighter
        cen = body.v[body.f].mean(1); rr = np.hypot(cen[:, 0], cen[:, 2])
        side = np.abs(cen[:, 1]) < h / 2 - 1e-4
        pr = np.cos(np.arctan2(cen[:, 2], cen[:, 0]) - clip[0])
        body.c[side & (pr > 0) & (rr * pr > clip[1] - 0.02)] = FRESH
    body_ = body
    parts = [xform(cylinder(face, r * 0.74, 0.014, 40), (0, h / 2, 0))]
    if emblem == 'star':
        parts.append(xform(star4(col, r * 0.42, 0.035), (0, h / 2 + 0.014, 0), (-math.pi / 2, 0, 0)))
    elif emblem == 'ring':
        parts.append(xform(lathe([(r * 0.5, 0), (r * 0.5, 0.03), (r * 0.36, 0.03), (r * 0.36, 0)], 28, col, cap_bottom=False, cap_top=False), (0, h / 2, 0)))
        parts.append(xform(icosphere(col, 1, r * 0.16), (0, h / 2 + 0.01, 0), scale=(1, 0.25, 1)))
    else:
        parts.append(xform(lathe([(r * 0.3, 0), (r * 0.18, 0.05), (0.001, 0.06)], 6, col), (0, h / 2 + 0.01, 0)))
    deco = merge(*parts)
    return merge(body_, deco, xform(deco, rot=(math.pi, 0, 0)))


def flat(m, x, z, h, top=0.0, ry=0.0, s=1.0):
    return obj(m, (x, top + h / 2 * s, z), (0, ry, 0), s)


def rod(col, p0, p1, r=0.02, n=6):
    p0, p1 = np.array(p0, float), np.array(p1, float); d = p1 - p0; L_ = float(np.linalg.norm(d)); u = d / L_
    rz = -math.asin(clamp(u[0], -1, 1)); rx = math.atan2(u[2], u[1])
    return obj(cylinder(col, r, L_, n), tuple(p0), (rx, 0, rz), casts=False)


def table(col_a, col_b, w=11.0, z0=-5.0, z1=4.0, gap='#2a1a10'):
    """Plank tabletop, top surface at y = 0, spanning z0..z1 (keep z1 well in front of the camera)."""
    d = z1 - z0; zc = (z0 + z1) / 2
    # planks are split into short segments along z so depth stays accurate (long faces made the seams wedge open)
    out = [obj(box(hexc(gap), w, 0.3, d + 2.0), (0, -0.45, zc - 1.0), casts=False)]   # runs past the back edge so seams never show sky
    n = int(w / 1.1); pw = w / n; ns = max(1, int(math.ceil(d / 0.8))); sl = d / ns
    for i in range(n):
        pb = box(hexc(col_a if i % 2 else col_b), pw - 0.04, 0.3, sl + 0.002)
        for j in range(ns):
            out.append(obj(pb, (-w / 2 + pw * (i + 0.5), -0.15, z0 + sl * (j + 0.5)), casts=False))
    return out


def stack(mesh, h, x, z, k, top=0.0, seed=0):
    rng = random.Random(seed)
    return [obj(mesh, (x + rng.uniform(-0.03, 0.03), top + h / 2 + h * i, z + rng.uniform(-0.03, 0.03)), (0, rng.uniform(0, 6), 0)) for i in range(k)]


def callout(fr, txt, col, pt, lx, ly, a, size=52):
    if a <= 0: return
    img = text_layer(txt, size, col, FB, stroke=6, scol=(10, 10, 30))
    cx = clamp(lx, img.shape[1] / 2 + 30, W - img.shape[1] / 2 - 30)
    ov = fr.copy()
    end_y = ly + (img.shape[0] / 2 - 6 if pt[1] > ly else -img.shape[0] / 2 + 6)
    cv2.line(ov, (int(cx), int(end_y)), (int(pt[0]), int(pt[1])), col, 6, L)
    cv2.circle(ov, (int(pt[0]), int(pt[1])), 11, col, -1, L)
    cv2.addWeighted(ov, a, fr, 1 - a, 0, fr)
    paste(fr, img, cx, ly, a)


def proj(cam, p): return cam.project(np.array([p], np.float32))[0]


def push_cam(eye, tgt, k, amt=0.08, fov=42):
    e, t_ = np.array(eye, float), np.array(tgt, float)
    return Cam(tuple(t_ + (e - t_) * (1 - amt * k)), tuple(t_), fov=fov)


# ---------- meshes ----------
HERO = coin_mesh(1.3, 0.19, SILVER, SILVER2, ridges=90, seed=1)
GOLDC = coin_mesh(0.42, 0.09, GOLD, GOLD2, emblem='dot')
SILC = coin_mesh(0.42, 0.09, SILVER, SILVER2, emblem='dot')
SMALL_G = coin_mesh(0.27, 0.08, GOLD, GOLD2, emblem='dot')
SMALL_S = coin_mesh(0.27, 0.08, SILVER, SILVER2, emblem='dot')


# ---------- s0: title, a big reeded coin spinning on its edge ----------
S0_PROPS = (stack(GOLDC, 0.09, -1.55, -1.7, 7, seed=1) + stack(SILC, 0.09, -0.8, -3.2, 4, seed=2) +
            stack(SILC, 0.09, 1.6, -1.5, 9, seed=3) + stack(GOLDC, 0.09, 0.9, -3.3, 5, seed=4) +
            [flat(GOLDC, -1.35, 0.7, 0.09, ry=0.4), flat(SILC, 1.4, 0.8, 0.09, ry=1.0)])
def s0(t):
    fr = gradient([(0, '#08221a'), (1, '#1d5a3e')]); motes(fr, t, 1, 40, (255, 226, 140), True, (2, 6))
    cam = push_cam((0, 3.0, 10.0), (0, 0.85, 0), ease(t / 4), 0.08)
    coin = obj(HERO, (0, 1.3, 0), (math.pi / 2, -0.9 + t * 0.7, 0))
    render(fr, cam, table('#a8693c', '#b77847', 11, -5, 8.2) + S0_PROPS + [coin])
    glow_at(fr, cam, (0.5, 2.0, 0.3), 40, (255, 250, 230), 0.35 + 0.25 * math.sin(t * 3))
    header(fr, ST['label'])
    pop(fr, text_layer('Why do coins have', 74, (255, 255, 255), FB, stroke=8, scol=(10, 40, 25), maxw=1040), 540, 1330, t, 0.3)
    pop(fr, text_layer('RIDGES?', 170, GOLD2, FB, stroke=12, scol=(80, 50, 5)), 540, 1515, t, 0.8, 0.45)
    return fr


# ---------- s1: balance scale, coins vs a gold bar ----------
PIV = np.array([0.0, 2.75, 0.0]); ARM = 1.3; HL = 1.75; PAN_R = 0.62
BRASS, BRASS2 = hexc('#d8a640'), hexc('#b8862c')
BASE = merge(cylinder(hexc('#5a3a22'), 0.75, 0.16, 12), xform(cylinder(BRASS2, 0.4, 0.1, 12), (0, 0.16, 0)))
POST = cylinder(BRASS, 0.07, PIV[1] - 0.26, 8)
BEAM = merge(box(BRASS, 2 * ARM + 0.12, 0.09, 0.12), xform(lathe([(0.001, 0), (0.12, 0.15), (0.001, 0.45)], 4, BRASS2), (0, 0.02, 0)))
PAN = lathe([(0.42, 0), (PAN_R, 0.1)], 14, BRASS)
def gold_bar():
    w0, d0, w1, d1, hh = 0.32, 0.18, 0.24, 0.12, 0.26
    v = [(-w0, 0, -d0), (w0, 0, -d0), (w0, 0, d0), (-w0, 0, d0), (-w1, hh, -d1), (w1, hh, -d1), (w1, hh, d1), (-w1, hh, d1)]
    f = [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4), (1, 2, 6), (1, 6, 5), (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7)]
    return Mesh(v, f, GOLD).orient()
BAR = gold_bar()
S1_N = 8; S1_T0, S1_DT = 0.55, 0.36
def s1_state(t):
    landed = sum(1 for k in range(S1_N) if t >= S1_T0 + k * S1_DT + 0.12)
    tgt = -0.2 * (1 - landed / S1_N)
    # smooth toward target with a little damped wobble after each landing
    th = -0.2
    for k in range(S1_N):
        tl = S1_T0 + k * S1_DT + 0.12
        if t >= tl:
            d = t - tl; step = 0.2 / S1_N
            th += step * (1 - math.exp(-d * 9) * math.cos(d * 14))
    return th
def s1(t, TM):
    fr = gradient([(0, '#2a170c'), (1, '#6b3f22')]); motes(fr, t, 3, 35, (255, 210, 130), True, (2, 6))
    cam = push_cam((0, 2.6, 9.6), (0, 1.65, 0), ease(t / TM['dur']), 0.08, fov=44)
    th = s1_state(t)
    objs = table('#8e5a32', '#9d663b', 12, -5, 7.8) + [obj(BASE), obj(POST, (0, 0.26, 0)), obj(BEAM, tuple(PIV), (0, 0, th)),
                                                     obj(icosphere(BRASS2, 1, 0.1), tuple(PIV))]
    pans = []
    for sgn in (-1, 1):
        E = PIV + np.array([sgn * ARM * math.cos(th), sgn * ARM * math.sin(th), 0])
        pc = E - np.array([0, HL, 0]); pans.append(pc)
        objs.append(obj(PAN, tuple(pc)))
        for a in (math.pi / 6, 5 * math.pi / 6, 3 * math.pi / 2):   # no string crosses in front of the pan contents
            objs.append(rod(hexc('#6b5a3a'), pc + np.array([PAN_R * 0.95 * math.cos(a), 0.1, PAN_R * 0.95 * math.sin(a)]), E, 0.014, 4))
    L_, R_ = pans
    objs.append(obj(BAR, tuple(R_ + np.array([0, 0.1, 0]))))
    for k in range(S1_N):
        t0 = S1_T0 + k * S1_DT
        if t < t0: continue
        m = SMALL_G if k % 2 else SMALL_S
        rest = L_[1] + 0.1 + 0.04 + 0.08 * k
        sc = bounce(clamp((t - t0) / 0.32))   # pops onto the stack (never passes through the beam or strings)
        if sc < 0.01: continue
        objs.append(obj(m, (L_[0] + 0.02 * math.sin(k * 2.3), rest, L_[2] + 0.02 * math.cos(k * 1.7)), (0, k * 0.7, 0), sc))
    objs += stack(GOLDC, 0.09, 3.0, -1.6, 6, seed=7) + stack(SILC, 0.09, -3.0, -1.4, 5, seed=8)
    render(fr, cam, objs)
    glow_at(fr, cam, tuple(R_ + np.array([0.1, 0.4, 0.2])), 45, (255, 240, 180), 0.35 + 0.2 * math.sin(t * 4))
    if t > TM['caps'][1][1]:
        a = clamp((t - TM['caps'][1][1]) / 0.3)
        callout(fr, 'metal = value!', GOLD2, proj(cam, tuple(L_ + np.array([-0.2, 0.5, 0.2]))), 330, 330, a)
    header(fr, ST['label']); kinetic_captions(fr, t, TM); return fr


# ---------- s2: scraping the edge of an old silver coin ----------
TH0 = math.radians(40); CR, CH = 1.25, 0.18
def s2_depth(t): return CR - 0.26 * ease((t - 0.3) / 2.6)
FILE = merge(box(hexc('#9aa3ae'), 1.7, 0.22, 0.12), *[xform(box(hexc('#5d6470'), 0.03, 0.222, 0.122), (-0.8 + 0.08 * i, 0, 0)) for i in range(21)])
HANDLE = cylinder(hexc('#8a4f2a'), 0.085, 0.75, 8)
def s2(t, TM):
    fr = gradient([(0, '#0b2327'), (1, '#1f5254')]); motes(fr, t, 4, 30, (210, 240, 255), True, (2, 5))
    tg = (0.45, 0.0, 0.9)
    cam = push_cam(orbit(tg, 9.6, 8, 40), tg, ease(t / TM['dur']), 0.08, fov=44)
    d = s2_depth(t)
    coin = coin_mesh(CR, CH, SILVER, SILVER2, 0, (TH0, d), emblem='star')
    nrm = np.array([math.cos(TH0), 0, math.sin(TH0)]); tan = np.array([-math.sin(TH0), 0, math.cos(TH0)])
    scraping = 0.3 < t < 3.0
    s = 0.32 * math.sin(t * 10) if scraping else 0.32 * math.sin(3.0 * 10) * math.exp(-(t - 3.0) * 4) if t > 3.0 else 0
    fc = nrm * (d + 0.062) + tan * s + np.array([0, 0.11, 0])
    ry = math.atan2(-math.cos(TH0), -math.sin(TH0))
    hp0 = fc + tan * 0.85; hp1 = hp0 + tan * 0.75
    objs = table('#c29a6b', '#b48b5c', 10, -4, 6.6) + [flat(coin, 0, 0, CH), obj(FILE, tuple(fc), (0, ry, 0)), rod(hexc('#8a4f2a'), hp0, hp1, 0.09, 8)]
    # shavings: fly off the contact point and settle in a little pile on the table
    rng = random.Random(5); pile_c = nrm * (CR + 0.55) + tan * 0.15
    for k in range(int(min(t, 3.0) * 9)):
        rng.seed(100 + k); born = 0.35 + k / 9
        if t < born: continue
        a_ = t - born; p0 = nrm * d + tan * rng.uniform(-0.3, 0.3) + np.array([0, CH, 0])
        tgt = pile_c + tan * rng.uniform(-0.28, 0.28) + nrm * rng.uniform(-0.18, 0.18)
        r3 = rng.uniform(0.03, 0.055); dur = 0.45
        u = clamp(a_ / dur); p = p0 + (tgt - p0) * u
        y = (1 - u) * p0[1] + u * r3 * 0.6 + 0.35 * math.sin(math.pi * u)
        chip = rock(SILVER2 if k % 3 else FRESH, 300 + k, r3, 0, 0.4)
        objs.append(obj(chip, (p[0], y, p[2]), (k, k * 2, 0), (1, 0.5, 1)))
    render(fr, cam, objs)
    if t > TM['caps'][1][1] - 0.2:
        a = clamp((t - TM['caps'][1][1] + 0.2) / 0.3)
        glow_at(fr, cam, tuple(pile_c + np.array([0, 0.05, 0])), 55, (255, 255, 255), 0.45 * a * (0.8 + 0.2 * math.sin(t * 6)))
        callout(fr, 'silver shavings', (220, 240, 255), proj(cam, tuple(pile_c + np.array([0, 0.04, 0]))), 820, 1180, a, 60)
    header(fr, ST['label']); kinetic_captions(fr, t, TM); return fr


# ---------- s3: ridged coin vs scraped coin ----------
R3 = 0.9; H3 = 0.16; CUT_A = math.pi / 2 - 0.35
C_OK = coin_mesh(R3, H3, SILVER, SILVER2, ridges=64)
C_CUT = coin_mesh(R3, H3, SILVER, SILVER2, ridges=64, clip=(CUT_A, 0.7))
def s3(t, TM):
    fr = gradient([(0, '#17163a'), (1, '#3c3577')]); motes(fr, t, 6, 35, (200, 200, 255), True, (2, 5))
    tg = (0, -0.25, 0.35)
    cam = push_cam(orbit(tg, 11.5, 0, 22), tg, ease(t / TM['dur']), 0.04, fov=42)
    k1 = 1.0; t2 = TM['caps'][1][1]
    objs = table('#d9c2a0', '#ccb38f', 10, -4, 8.4) + stack(GOLDC, 0.09, -1.9, -2.3, 4, seed=9) + stack(SILC, 0.09, 1.95, -2.1, 6, seed=10)
    if k1 > 0.01: objs.append(flat(C_OK, -1.08, 0.2, H3, ry=-t * 0.5, s=k1))
    if k1 > 0.01: objs.append(flat(C_CUT, 1.08, 0.2, H3, ry=0.0, s=k1))
    render(fr, cam, objs)
    a1 = clamp((t - 0.7) / 0.3)
    callout(fr, 'ridges', GOLD2, proj(cam, (-1.08 - 0.38, H3 * 0.5, 0.2 + 0.81)), 250, 1260, a1)
    if t > t2:
        a2 = clamp((t - t2) / 0.3)
        p = proj(cam, (1.08 + 0.7 * math.cos(CUT_A), H3 * 0.5, 0.2 + 0.7 * math.sin(CUT_A)))
        add_glow(fr, p[0], p[1], 70, (255, 190, 150), 0.28 * a2 * (0.7 + 0.3 * math.sin(t * 8)))
        callout(fr, 'scraped!', (255, 140, 120), p, 830, 1260, a2, 60)
    header(fr, ST['label']); kinetic_captions(fr, t, TM); return fr


# ---------- s4: today's coins (US sizes, mm / 20) ----------
QUARTER = coin_mesh(1.213, 0.175, NICKEL, NICKEL2, ridges=80, emblem='star')
NICK = coin_mesh(1.06, 0.195, NICKEL, NICKEL2, emblem='ring')
PENNY = coin_mesh(0.953, 0.152, COPPER, COPPER2, emblem='dot')
DIME = coin_mesh(0.895, 0.135, NICKEL, NICKEL2, ridges=60, emblem='star')
S4 = [(QUARTER, -1.35, -1.35, 0.175), (NICK, 1.35, -1.3, 0.195), (DIME, -1.2, 1.1, 0.135), (PENNY, 1.2, 1.1, 0.152)]
def s4(t, TM):
    fr = gradient([(0, '#0b2f20'), (1, '#2b7a52')]); motes(fr, t, 7, 35, (220, 255, 230), True, (2, 5))
    tg = (0, -0.2, 0.1)
    cam = push_cam(orbit(tg, 13.0, 0, 34), tg, ease(t / TM['dur']), 0.05, fov=42)
    objs = table('#f0dcc0', '#e4cdae', 10, -4.5, 9.2, gap='#9a7f60')
    for i, (m, x, z, h) in enumerate(S4):
        k = 1.0
        if k > 0.01: objs.append(flat(m, x, z, h, ry=0.3 * i, s=k))
    render(fr, cam, objs)
    t2 = TM['caps'][1][1]
    if t > t2:
        a = clamp((t - t2) / 0.3)
        pd = proj(cam, (-1.2, 0.07, 1.1 + 0.895)); pp = proj(cam, (1.2, 0.076, 1.1 + 0.953))
        for p, ph in ((pd, 0.0), (pp, 0.5)):
            for j in range(2):
                u = ((t - t2) * 1.1 + ph + j * 0.5) % 1.0
                rr = int(20 + 70 * u); col = tuple(int(c * (1 - u) * a) for c in (255, 255, 255))
                ov = fr.copy(); cv2.circle(ov, (int(p[0]), int(p[1])), rr, (255, 255, 255), 5, L)
                cv2.addWeighted(ov, (1 - u) * a * 0.8, fr, 1 - (1 - u) * a * 0.8, 0, fr)
        callout(fr, 'ridges', GOLD2, pd, 250, 1250, a)
        callout(fr, 'smooth', (255, 190, 150), pp, 830, 1250, a)
    header(fr, ST['label']); kinetic_captions(fr, t, TM); return fr


# ---------- s5: end card ----------
LOGO_COIN = coin_mesh(1.0, 0.16, GOLD, GOLD2, ridges=40, emblem='star')
def s5(t):
    fr = gradient([(0, '#0a2a1e'), (1, '#1f6a48')]); motes(fr, t, 8, 50, (255, 225, 150), True, (2, 6))
    cam = Cam((0, 0, 6), (0, 0, 0))
    render(fr, cam, [obj(LOGO_COIN, (0, 1.3, 0), (math.pi / 2, 0.7 * math.sin(t * 2.4), 0), 0.95 * bounce(t / 0.6))], ambient=0.7, diffuse=0.45, shadows=False)
    pop(fr, text_layer('Follow', 70, (255, 255, 255), FB), 540, 920, t, 0.2)
    pop(fr, text_layer('WHYZZLE', 160, (255, 214, 140), FB, stroke=8, scol=(20, 40, 25)), 540, 1060, t, 0.4)
    pop(fr, text_layer('for something new every day.', 56, (220, 255, 230), FM), 540, 1190, t, 0.7)
    return fr


def build(TM):
    return [s0, lambda t: s1(t, TM[1]), lambda t: s2(t, TM[2]), lambda t: s3(t, TM[3]), lambda t: s4(t, TM[4]), s5]
