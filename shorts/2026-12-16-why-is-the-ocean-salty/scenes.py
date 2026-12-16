import math, random, numpy as np, cv2
from lib import *
from lib3d import *

MOOD = 'upbeat'; MUSIC_VOL = 0.2
SAME_VIEW = {4}   # shot 4 continues shot 3's tank view
SFX = []
ST = SERIES['nature']
SALT = (250, 250, 252)
WATER, WATER_TOP = hexc('#2f8fe0'), hexc('#7fd3ff')

# ---------- shared landscape: mountains -> river -> sea (s0, s1, s2) ----------
RIVER = [(-0.75, -1.55), (-0.55, -1.2), (0.1, -0.8), (0.35, 0.1), (0.05, 0.9), (0.55, 1.8), (0.9, 3.2)]

def _resample(pts, n):
    p = np.array(pts, float); seg = np.linalg.norm(np.diff(p, axis=0), axis=1); s = np.concatenate([[0], np.cumsum(seg)])
    u = np.linspace(0, s[-1], n)
    return np.stack([np.interp(u, s, p[:, 0]), np.interp(u, s, p[:, 1])], 1)
RPATH = _resample(RIVER, 140)

def _dist_path(x, z):
    return float(np.min(np.hypot(RPATH[:, 0] - x, RPATH[:, 1] - z)))

def land_h(x, z, carve=True):
    h = 0.55 - 0.32 * z
    h += 3.0 * math.exp(-((x + 1.6) ** 2 + (z + 3.2) ** 2) / (2 * 1.5 ** 2))
    h += 2.2 * math.exp(-((x - 2.0) ** 2 + (z + 3.9) ** 2) / (2 * 1.3 ** 2))
    h += 1.4 * math.exp(-((x + 4.2) ** 2 + (z + 1.8) ** 2) / (2 * 1.2 ** 2))
    if carve: h -= 0.38 * math.exp(-(_dist_path(x, z) / 0.3) ** 2)
    return max(-0.7, h)

def land_col(p):
    y = p[1]
    if y < 0.08: return hexc('#f0d38c')
    if y < 1.2: return hexc('#63c96e')
    if y < 2.0: return hexc('#4fae5f')
    if y < 3.15: return hexc('#8d7a6d')
    return hexc('#f4f6fa')
LAND = grid(84, 72, 13, 11, land_h, land_col, seed=7)

def river_mesh(t):
    v, f, c = [], [], []
    for i, (x, z) in enumerate(RPATH):
        j = min(i, len(RPATH) - 2); d = RPATH[j + 1] - RPATH[j]; d = d / np.linalg.norm(d); nx, nz = -d[1], d[0]
        w = (0.1 + 0.09 * i / len(RPATH)) * ease(i / 14)      # tapers to a point at the spring
        hc = land_h(x, z) + 0.04                                 # sits in the carved channel; banks rise around it
        for s in (-1, 1):
            v.append((x + s * w * nx, hc, z + s * w * nz))
    for i in range(len(RPATH) - 1):
        a = 2 * i; f += [(a, a + 2, a + 3), (a, a + 3, a + 1)]
        ph = ((i - t * 14) % 11) / 11
        c += [lerpc(hexc('#3aa6ec'), hexc('#7cccf5'), max(0, math.sin(ph * math.pi * 2)) ** 3)] * 2
    m = Mesh(v, f, (0, 0, 0)).orient(up=True); m.c = np.array(c, np.float32); return m
RIVER_H = [land_h(x, z) + 0.04 for x, z in RPATH]

def sea(t, size=40, n=70):
    return grid(n, n, size, size, lambda x, z: 0.04 * math.sin(x * 0.9 + t * 2.0) + 0.03 * math.cos(z * 1.1 + t * 1.6),
                lambda p: hexc('#33b6de') if p[1] > 0 else hexc('#2299cc'), seed=9)

def _tree_spots():
    rng = random.Random(5); out = []
    while len(out) < 26:
        x, z = rng.uniform(-5.5, 5.5), rng.uniform(-4.5, 1.6)
        h = land_h(x, z)
        if 0.25 < h < 1.6 and _dist_path(x, z) > 0.55 and all(math.hypot(x - a, z - b) > 0.55 for a, b, _ in out):
            out.append((x, z, h))
    return out
TREES = [obj(tree(i, 0.55), (x, h - 0.04, z), (0, i, 0)) for i, (x, z, h) in enumerate(_tree_spots())]
FAR = [obj(far_island(80 + i, s, '#7cc98a'), (x, -0.1, z), (0, i, 0), casts=False) for i, (x, z, s) in enumerate([(-15, -14, 1.2), (16, -12, 1.5), (22, 2, 1.0)])]
CLOUDS = [(cloud(90 + i, s), x, y, z) for i, (x, y, z, s) in enumerate([(-8, 7.5, -16, 1.6), (6, 8.5, -19, 2.0), (14, 6.5, -12, 1.3), (-16, 9, -22, 2.2)])]
HORIZON = (232, 246, 255)

def landscape(fr, cam, t, extra=(), sky=None):
    fr[:] = sky if sky is not None else sun_sky(sun=(220, 380))
    cl = [obj(c, (x + t * 0.3, y, z), casts=False) for c, x, y, z in CLOUDS]
    render(fr, cam, [obj(sea(t), casts=False), obj(LAND), obj(river_mesh(t), casts=False)] + TREES + FAR + cl + list(extra),
           fog=(HORIZON, 16, 50))

def speck_mesh(i, s=0.07):
    return xform(box(SALT, s, s, s), rot=(0.6 * i, 0.9 * i, 0.3 * i))

# ---------- s0: title over the coast ----------
def s0(t):
    fr = np.zeros((H, W, 3), np.uint8)
    k = ease(t / 2.9)
    tgt = (-0.3, 1.0, -1.2)
    cam = Cam(orbit(tgt, lerp(16.5, 15.0, k), 8, 17), tgt, fov=50)
    landscape(fr, cam, t)
    birds_2d(fr, t, 3, 4, 430)
    header(fr, ST['label'], clamp(t / 0.3))
    pop(fr, text_layer('Why is the ocean', 72, (255, 255, 255), FB, stroke=8, scol=(15, 40, 70), maxw=1040), 540, 1330, t, 0.3)
    pop(fr, text_layer('SO SALTY?', 165, (255, 255, 255), FB, stroke=12, scol=(20, 90, 160)), 540, 1515, t, 0.8, 0.45)
    return fr

# ---------- s1: rain on the mountain ----------
RAIN_CLOUDS = [(xform(cloud(200 + i, s), scale=1.0), x, y, z) for i, (x, y, z, s) in enumerate([(-2.4, 5.4, -3.0, 1.4), (-0.2, 5.7, -3.6, 1.5), (-1.3, 5.9, -4.6, 1.3)])]
for _c, *_ in RAIN_CLOUDS: _c.c[:] = (176, 186, 204)
DROP = box(hexc('#9fdcff'), 0.025, 0.26, 0.025); DROP.e[:] = True
random.seed(3)
DROPS = [(random.uniform(-3.4, 0.9), random.uniform(-4.4, -1.6), random.random()) for _ in range(70)]
ACID_AT = (-2.3, -2.2)        # a denser patch of rain the "acidic" label points into
DROPS += [(ACID_AT[0] + random.uniform(-0.25, 0.25), ACID_AT[1] + random.uniform(-0.25, 0.25), i / 10 + random.uniform(0, 0.05)) for i in range(10)]
RAIN_TOP = 5.0
CHIP = rock(hexc('#d9cfc4'), 77, 1.0, 0, 0.3)
random.seed(8)
BITS = []
while len(BITS) < 14:
    x, z = random.uniform(-2.8, 0.2), random.uniform(-3.4, -1.4)
    if _dist_path(x, z) > 0.35 and 2.05 < land_h(x, z) < 3.05: BITS.append((x, z, random.random() * 1.2))

def s1(t, TM):
    fr = gradient([(0, '#7f9cc0'), (0.55, '#b8cde4'), (1, '#e6eef8')])
    tgt = (-1.1, 2.3, -2.8)
    cam = Cam(orbit(tgt, lerp(8.4, 7.6, ease(t / TM['dur'])), 12, 16), tgt, fov=50)
    extra, splashes = [], []
    for i, (x, z, ph) in enumerate(DROPS):
        gh = land_h(x, z); p = (t * 1.1 + ph) % 1.0
        y = RAIN_TOP - p * (RAIN_TOP - gh + 0.4)
        if y - 0.13 > gh: extra.append(obj(DROP, (x, y, z), casts=False))
        elif y > gh - 0.4 and abs(land_h(x + 0.05, z) - gh) < 0.04 and abs(land_h(x, z + 0.05) - gh) < 0.04:   # rings only on gentle ground
            splashes.append((x, gh, z, (gh - y + 0.13) / 0.53))
    for c, x, y, z in RAIN_CLOUDS: extra.append(obj(c, (x + 0.1 * math.sin(t * 0.6), y, z), casts=False))
    t_bits = TM['caps'][2][1]
    for i, (x, z, d) in enumerate(BITS):
        a = (t - t_bits - d * 0.8) / 0.35
        if a > 0:
            s = 0.11 * min(1, bounce(a))
            k = np.argmin(np.hypot(RPATH[:, 0] - x, RPATH[:, 1] - z)); rx, rz = RPATH[k]
            m = ease((t - t_bits - d * 0.8 - 0.35) / 1.4)          # chip tumbles down the slope toward the river
            px, pz = lerp(x, rx, m * 0.85), lerp(z, rz, m * 0.85)
            extra.append(obj(CHIP, (px, land_h(px, pz) + s * 0.45, pz), (m * 6 + i, m * 4, 0), s))
    sky = fr.copy()
    landscape(fr, cam, t, extra, sky=sky)
    for x, gh, z, a in splashes:            # little splash rings where drops land
        pr = cam.project(np.array([[x, gh + 0.02, z]], np.float32))[0]
        if pr[2] > 0.1:
            r = int(cam.f * (0.05 + 0.12 * a) / pr[2]); ov = fr.copy()
            cv2.ellipse(ov, (int(pr[0]), int(pr[1])), (r, max(1, r // 3)), 0, 0, 360, (225, 245, 255), 2, L)
            cv2.addWeighted(ov, 0.8 * (1 - a), fr, 1 - 0.8 * (1 - a), 0, fr)
    for i, (x, z, d) in enumerate(BITS):    # glints on freed salt bits
        a = t - t_bits - d * 0.8
        if 0 < a < 0.6:
            pr = cam.project(np.array([[x, land_h(x, z) + 0.12, z]], np.float32))[0]
            sparkle(fr, pr[0], pr[1], int(22 * math.sin(a / 0.6 * math.pi)), (255, 255, 255))
    if t > TM['caps'][1][1] + 0.2:
        callout(fr, cam, 'slightly acidic', (170, 230, 255), (ACID_AT[0], land_h(*ACID_AT) + 0.9, ACID_AT[1]), 330, 560, clamp((t - TM['caps'][1][1] - 0.2) / 0.3))
    header(fr, ST['label']); kinetic_captions(fr, t, TM); return fr

def callout(fr, cam, txt, col, at3d, lx, ly, a):
    if a <= 0: return
    pt = cam.project(np.array([at3d], np.float32))[0]
    img = text_layer(txt, 48, col, FB, stroke=6, scol=(10, 20, 40))
    sy = ly if pt[1] > ly - 50 else ly - 50 - img.shape[0] / 2     # leave from the label's top edge when the target is above
    ov = fr.copy(); cv2.line(ov, (int(lx), int(sy)), (int(pt[0]), int(pt[1])), col, 5, L)
    cv2.circle(ov, (int(pt[0]), int(pt[1])), 9, col, -1, L); cv2.addWeighted(ov, a, fr, 1 - a, 0, fr)
    cx = clamp(lx, img.shape[1] / 2 + 24, W - img.shape[1] / 2 - 24)
    paste(fr, img, cx, ly - 50, a)

# ---------- s2: the river carries salt to the sea ----------
def path_point(u):
    k = u * (len(RPATH) - 1); i = int(min(k, len(RPATH) - 2)); f = k - i
    x, z = RPATH[i] * (1 - f) + RPATH[i + 1] * f; y = RIVER_H[i] * (1 - f) + RIVER_H[i + 1] * f
    return x, y, z

def s2(t, TM):
    fr = np.zeros((H, W, 3), np.uint8)
    tgt = (-0.2, 1.0, -0.6)
    cam = Cam(orbit(tgt, lerp(11.0, 10.2, ease(t / TM['dur'])), -14, 34), tgt, fov=50)
    extra = []
    for i in range(16):
        u = 0.08 + 0.92 * ((t * 0.11 + i / 16) % 1.0)
        x, y, z = path_point(u)
        if y < -0.05: continue
        extra.append(obj(speck_mesh(i), (x, y + 0.04, z), (t * 2, t * 3, 0), 1.0, casts=False))
    landscape(fr, cam, t, extra, sky=sun_sky(sun=(860, 330)))
    birds_2d(fr, t, 5, 3, 420)
    if t > TM['caps'][1][1] + 0.4:
        a = clamp((t - TM['caps'][1][1] - 0.4) / 0.3)
        x, y, z = path_point(0.5); callout(fr, cam, 'river', (170, 230, 255), (x, y, z), 860, 760, a)
    header(fr, ST['label']); kinetic_captions(fr, t, TM); return fr

# ---------- s3 / s4: a tank of seawater in the sun ----------
TANK_W, TANK_D, BASE_H, RIM = 3.0, 1.4, 0.14, 1.9
TABLE = box(hexc('#c9874e'), 30, 0.24, 14)
PLINTH = box(hexc('#8a5a3a'), TANK_W + 0.24, BASE_H, TANK_D + 0.24)
POST = box(hexc('#e6f4ff'), 0.06, RIM - BASE_H, 0.06)
RAIL_X = box(hexc('#e6f4ff'), TANK_W + 0.06, 0.06, 0.06)
RAIL_Z = box(hexc('#e6f4ff'), 0.06, 0.06, TANK_D + 0.06)
def water_box(level):
    h = level - BASE_H; m = box(WATER, TANK_W, h, TANK_D)
    m.paint(lambda p: WATER_TOP if p[1] > h / 2 - 1e-3 else WATER)
    return obj(m, (0, BASE_H + h / 2, 0), casts=False)
def tank_objs(level):
    o = [obj(TABLE, (0, -0.12, 0)), obj(PLINTH, (0, BASE_H / 2, 0)), water_box(level)]
    for sx in (-1, 1):
        for sz in (-1, 1): o.append(obj(POST, (sx * TANK_W / 2, (BASE_H + RIM) / 2, sz * TANK_D / 2)))
    for sz in (-1, 1): o.append(obj(RAIL_X, (0, RIM, sz * TANK_D / 2)))
    for sx in (-1, 1): o.append(obj(RAIL_Z, (sx * TANK_W / 2, RIM, 0)))
    return o

TANK_CAM = Cam((-0.3, 2.2, 8.9), (-0.3, 1.55, 0), fov=50)
random.seed(21)
SPECKS = [(random.uniform(-0.94, 0.94), random.uniform(0.06, 0.92), random.random() * 6.28) for _ in range(90)]
FRONT = TANK_D / 2 + 0.002

def draw_salt(fr, cam, t, level, n, enter=None):
    """Salt grains seen through the front glass: drawn only inside the water's front face."""
    quad = cam.project(np.array([[-TANK_W / 2, BASE_H, FRONT], [TANK_W / 2, BASE_H, FRONT], [TANK_W / 2, level, FRONT], [-TANK_W / 2, level, FRONT]], np.float32))
    mask = np.zeros(fr.shape[:2], np.uint8); cv2.fillPoly(mask, [np.round(quad[:, :2]).astype(np.int32)], 255)
    lay = fr.copy()
    for i in range(n):
        u, v, ph = SPECKS[i]
        x = u * TANK_W / 2 * 0.95 + 0.03 * math.sin(t * 1.3 + ph); y = BASE_H + 0.05 + v * (level - BASE_H - 0.12) + 0.03 * math.sin(t * 1.7 + ph)
        if enter is not None and i >= enter[0]:
            a = clamp((t - enter[1] - (i - enter[0]) * enter[2]) / 0.9)
            if a <= 0: continue
            x = lerp(-TANK_W / 2 + 0.05, x, ease(a))
        p = cam.project(np.array([[x, y, FRONT]], np.float32))[0]
        r = cam.f * 0.035 / p[2]; ang = ph + t * 0.8
        pts = np.array([[p[0] + r * math.cos(ang + k * math.pi / 2), p[1] + r * math.sin(ang + k * math.pi / 2)] for k in range(4)], np.int32)
        cv2.fillPoly(lay, [pts], SALT, L); cv2.polylines(lay, [pts], True, (190, 215, 235), 2, L)
    m = mask > 0; fr[m] = lay[m]
    return quad

def glass(fr, cam, level):
    """Faint front pane above the water + a couple of highlights."""
    q = cam.project(np.array([[-TANK_W / 2, level, FRONT], [TANK_W / 2, level, FRONT], [TANK_W / 2, RIM, FRONT], [-TANK_W / 2, RIM, FRONT]], np.float32))
    ov = fr.copy(); cv2.fillPoly(ov, [np.round(q[:, :2]).astype(np.int32)], (235, 248, 255), L); cv2.addWeighted(ov, 0.12, fr, 0.88, 0, fr)
    full = cam.project(np.array([[-TANK_W / 2, BASE_H, FRONT], [-TANK_W / 2, RIM, FRONT], [TANK_W / 2, RIM, FRONT]], np.float32))
    for f0, f1 in ((0.12, 0.2), (0.24, 0.27)):
        a = full[0, :2] + (full[2, :2] - full[1, :2]) * f0; b = full[1, :2] + (full[2, :2] - full[1, :2]) * f1
        ov = fr.copy(); cv2.line(ov, (int(a[0]), int(a[1] - 20)), (int(b[0]), int(b[1] + 30)), (255, 255, 255), 14, L); cv2.addWeighted(ov, 0.18, fr, 0.82, 0, fr)

def sunny_bg(t):
    fr = gradient([(0, '#ffb35c'), (0.45, '#ffd99a'), (1, '#fff2d8')])
    for k in range(12):
        a = k * math.pi / 6 + t * 0.15; ov = fr.copy()
        cv2.line(ov, (250, 430), (int(250 + 1400 * math.cos(a)), int(430 + 1400 * math.sin(a))), (255, 244, 205), 46, L)
        cv2.addWeighted(ov, 0.18, fr, 0.82, 0, fr)
    add_glow(fr, 250, 430, 180, (255, 220, 150), 0.6); cv2.circle(fr, (250, 430), 95, (255, 246, 200), -1, L)
    return fr

random.seed(31)
VAPOR = [(random.uniform(-1.3, 1.3), random.uniform(-0.5, 0.5), random.random()) for _ in range(14)]
DROPLET = icosphere(hexc('#8fd8ff'), 1, 1.0); DROPLET.e[:] = True

def tank_shot(fr, t, level, nsalt, vapor=1.0, enter=None):
    cam = TANK_CAM
    extra = []
    if vapor > 0:
        for i, (x, z, ph) in enumerate(VAPOR):
            p = (t * 0.45 + ph) % 1.0
            s = 0.04 * math.sin(p * math.pi) * vapor
            if s > 0.005: extra.append(obj(DROPLET, (x, level + 0.06 + p * 1.6, z), (0, 0, 0), s, casts=False))
    render(fr, cam, tank_objs(level) + extra)
    draw_salt(fr, cam, t, level, nsalt, enter)
    glass(fr, cam, level)
    if vapor > 0:
        for j, x in enumerate((-0.9, 0.1, 0.9)):
            smoke_column(fr, cam, (x, level + 0.1, 0), t + 2 + j, rate=2.5, life=2.0, rise=0.75, grow=0.3, r0=0.12,
                         col=(255, 255, 255), alpha=0.7 * vapor, drift=(0.05, 0, 0), seed=40 + j, max_y=level + 1.8)
    return cam

def s3(t, TM):
    fr = sunny_bg(t)
    level = lerp(1.6, 1.32, ease(t / TM['dur']))
    cam = tank_shot(fr, t, level, 40)
    t2 = TM['caps'][1][1]
    callout(fr, cam, 'water vapor', (40, 120, 200), (0.1, level + 0.75, 0), 830, 560, clamp((t - 1.2) / 0.3))
    if t > t2:
        i = max(range(40), key=lambda j: -SPECKS[j][0] * 0.3 + SPECKS[j][1] if SPECKS[j][0] < -0.3 else -9)   # a grain near the top left
        u, v, ph = SPECKS[i]; x = u * TANK_W / 2 * 0.95 + 0.03 * math.sin(t * 1.3 + ph); y = BASE_H + 0.05 + v * (level - BASE_H - 0.12) + 0.03 * math.sin(t * 1.7 + ph)
        callout(fr, cam, 'salt stays', (255, 255, 255), (x, y, FRONT), 250, 700, clamp((t - t2) / 0.3))
    header(fr, ST['label']); kinetic_captions(fr, t, TM); return fr

def s4(t, TM):
    fr = sunny_bg(t + 5.863)
    level = 1.32
    cam = tank_shot(fr, t + 5.863, level, 40 + int(clamp((t - 0.1) / 3.6) * 50), lerp(1.0, 0.6, ease(t / 1.2)), enter=(40, 0.1, 0.072))
    # "from rivers" arrow coming in from the left, into the tank's left wall
    a = clamp((t - 0.2) / 0.3)
    if a > 0:
        tip = cam.project(np.array([[-TANK_W / 2 - 0.08, (BASE_H + level) / 2 + 0.25, FRONT]], np.float32))[0]
        ov = fr.copy(); cv2.arrowedLine(ov, (40, int(tip[1])), (int(tip[0]), int(tip[1])), (30, 110, 200), 14, L, tipLength=0.3)
        cv2.addWeighted(ov, a, fr, 1 - a, 0, fr)
        img = text_layer('from rivers', 44, (30, 110, 200), FB, stroke=6, scol=(255, 255, 255), maxw=170)
        paste(fr, img, img.shape[1] / 2 + 16, int(tip[1]) - img.shape[0] / 2 - 22, a)
    header(fr, ST['label']); kinetic_captions(fr, t, TM); return fr

# ---------- s5: one liter of seawater vs. its salt ----------
BOTTLE = merge(lathe([(0.5, 0), (0.55, 0.12), (0.55, 1.55), (0.36, 1.95), (0.2, 2.2), (0.2, 2.38)], 12, WATER),
               xform(cylinder(hexc('#1f5fa8'), 0.23, 0.2, 12), (0, 2.34, 0)),
               lathe([(0.575, 0.55), (0.575, 1.15)], 12, hexc('#ffffff'), cap_bottom=False, cap_top=False),
               lathe([(0.58, 0.75), (0.58, 0.92)], 12, hexc('#3aa6ec'), cap_bottom=False, cap_top=False))
PLATE = cylinder(hexc('#ff8a5c'), 0.72, 0.06, 14)
PILE = lathe([(0.55, 0), (0.42, 0.14), (0.24, 0.27), (0.001, 0.36)], 11, SALT, 12, 0.025, cap_top=False)
TABLE2 = box(hexc('#7ad1b4'), 14, 0.24, 12)

def word_time(TM, ci, word_idx):
    c, t0, dur = TM['caps'][ci][:3]; ws = c.replace('…', ' ').split(); wts = np.array([len(w) + 2 for w in ws], float)
    return t0 + wts[:word_idx].sum() / wts.sum() * dur

def s5(t, TM):
    fr = gradient([(0, '#2a9d8f'), (0.6, '#9fe3d3'), (1, '#e8fbf5')])
    motes(fr, t, 7, 34, (255, 255, 255), True, (3, 7))
    cam = Cam((0.05, 1.5, lerp(7.6, 7.2, ease(t / TM['dur']))), (0.05, 1.35, 0), fov=50)
    tw = word_time(TM, 0, 7)                 # "35"
    g = bounce((t - tw + 0.15) / 0.6)
    objs = [obj(TABLE2, (0, -0.12, 0)), obj(BOTTLE, (-0.95, 0, 0), (0, 0.4, 0)), obj(PLATE, (1.1, 0, 0.1))]
    if g > 0.01: objs.append(obj(PILE, (1.1, 0.06, 0.1), (0, 0.3, 0), (1, max(0.02, g), 1)))
    render(fr, cam, objs)
    callout(fr, cam, '1 liter of seawater', (255, 255, 255), (-0.95, 1.9, 0.3), 330, 470, clamp((t - word_time(TM, 0, 2)) / 0.3))
    callout(fr, cam, '35 g of salt', (255, 240, 150), (1.1, 0.3, 0.2), 790, 760, clamp((t - tw - 0.2) / 0.3))
    header(fr, ST['label']); kinetic_captions(fr, t, TM); return fr

STAR = star4(hexc('#bff3ff'), 1.0, 0.35)
def s6(t):
    fr = gradient([(0, '#0b2a4a'), (1, '#145a7a')]); motes(fr, t, 6, 50, (200, 240, 255), True, (2, 6))
    cam = Cam((0, 0, 6), (0, 0, 0))
    render(fr, cam, [obj(STAR, (0, 1.05, 0), (0.25, t * 2.2, 0), 0.85 * bounce(t / 0.6))], ambient=0.7, diffuse=0.45, shadows=False)
    pop(fr, text_layer('Follow', 70, (255, 255, 255), FB), 540, 920, t, 0.2)
    pop(fr, text_layer('WHYZZLE', 160, (190, 240, 255), FB, stroke=8, scol=(10, 30, 60)), 540, 1060, t, 0.4)
    pop(fr, text_layer('for something new every day.', 56, (220, 235, 255), FM), 540, 1190, t, 0.7)
    return fr

def build(TM):
    return [s0, lambda t: s1(t, TM[1]), lambda t: s2(t, TM[2]), lambda t: s3(t, TM[3]),
            lambda t: s4(t, TM[4]), lambda t: s5(t, TM[5]), s6]
