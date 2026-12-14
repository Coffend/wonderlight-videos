import math, random, numpy as np, cv2
from lib import *

MOOD = 'warm'
ST = SERIES['nature']
BG = gradient(ST['bg'])
WATER = (40, 110, 120)
PINK, PALE, GRAY = (255, 120, 170), (245, 215, 225), (170, 170, 175)

def bez(p0, p1, p2, p3, n=40):
    t = np.linspace(0, 1, n)[:, None]
    return ((1-t)**3*p0 + 3*(1-t)**2*t*p1 + 3*(1-t)*t**2*p2 + t**3*p3).astype(np.int32)

def flamingo(fr, x, y, s, col, dip=0.0):
    """Side-view flamingo; (x,y) = body centre. dip 0..1 lowers the head to the water."""
    dark = tuple(int(c * 0.75) for c in col)
    # legs
    cv2.line(fr, (int(x), int(y + 30*s)), (int(x - 10*s), int(y + 170*s)), dark, max(2, int(9*s)), L)
    cv2.line(fr, (int(x - 10*s), int(y + 170*s)), (int(x - 6*s), int(y + 300*s)), dark, max(2, int(9*s)), L)
    cv2.line(fr, (int(x + 12*s), int(y + 30*s)), (int(x + 40*s), int(y + 120*s)), dark, max(2, int(9*s)), L)
    cv2.line(fr, (int(x + 40*s), int(y + 120*s)), (int(x - 5*s), int(y + 150*s)), dark, max(2, int(9*s)), L)
    # body + wing
    cv2.ellipse(fr, (int(x), int(y)), (int(95*s), int(58*s)), -12, 0, 360, col, -1, L)
    cv2.ellipse(fr, (int(x - 10*s), int(y - 5*s)), (int(70*s), int(35*s)), -15, 0, 360, dark, -1, L)
    cv2.fillPoly(fr, [np.array([[x - 85*s, y - 10*s], [x - 150*s, y + 5*s], [x - 80*s, y + 25*s]], np.int32)], col, L)
    # neck (S-curve) + head
    hx, hy = x + lerp(55, 160, dip)*s, y + lerp(-250, 290, dip)*s
    p = bez(np.array([x + 70*s, y - 20*s]), np.array([x + lerp(150, 200, dip)*s, y + lerp(-90, -80, dip)*s]), np.array([x + lerp(-20, 230, dip)*s, y + lerp(-170, 60, dip)*s]), np.array([hx, hy]))
    cv2.polylines(fr, [p], False, col, max(3, int(22*s)), L)
    cv2.circle(fr, (int(hx), int(hy)), int(24*s), col, -1, L)
    bx, by = hx + 38*s, hy + 22*s
    cv2.fillPoly(fr, [np.array([[hx + 14*s, hy - 10*s], [bx, by], [hx + 6*s, hy + 16*s]], np.int32)], (245, 240, 230), L)
    cv2.fillPoly(fr, [np.array([[hx + 30*s, hy + 8*s], [bx, by], [hx + 24*s, hy + 22*s]], np.int32)], (25, 25, 25), L)
    cv2.circle(fr, (int(hx + 6*s), int(hy - 6*s)), max(2, int(4*s)), (20, 20, 20), -1, L)

def water(fr, y=1250, t=0):
    pts = [[x, int(y + 10*math.sin(x/60 + t*2))] for x in range(0, 1081, 12)] + [[1080, 1920], [0, 1920]]
    ov = fr.copy(); cv2.fillPoly(ov, [np.array(pts, np.int32)], WATER, L); cv2.addWeighted(ov, 0.8, fr, 0.2, 0, fr)

def s0(t):
    fr = BG.copy(); add_glow(fr, 540, 760, 160, (255, 140, 180), 0.35 * ease(t / 0.6))
    flamingo(fr, 500, lerp(900, 820, ease(t / 0.7)), 1.25, PINK)
    header(fr, ST['label'], clamp(t / 0.3))
    pop(fr, text_layer('Why are flamingos', 84, (255, 255, 255), FB, stroke=6, scol=(20, 40, 25)), 540, 1330, t, 0.4)
    pop(fr, text_layer('PINK?', 220, PINK, FB, stroke=10, scol=(60, 15, 40)), 540, 1500, t, 0.9, 0.45)
    return fr

def chick(fr, x, y, s, col):
    for dx, dy, r in [(0, 0, 70), (-40, 20, 45), (40, 20, 45), (0, 45, 50)]:
        cv2.circle(fr, (int(x + dx*s), int(y + dy*s)), int(r*s), col, -1, L)
    cv2.circle(fr, (int(x + 30*s), int(y - 80*s)), int(42*s), col, -1, L)
    cv2.fillPoly(fr, [np.array([[x + 62*s, y - 88*s], [x + 100*s, y - 70*s], [x + 60*s, y - 66*s]], np.int32)], (60, 60, 60), L)
    cv2.circle(fr, (int(x + 40*s), int(y - 92*s)), int(6*s), (20, 20, 20), -1, L)

def s1(t, TM):
    fr = BG.copy(); p = back((t - 0.2) / 0.5)
    chick(fr, 540, 900, 1.6 * clamp(p, 0, 1.2), GRAY)
    if t > TM['caps'][-1][1]:
        k = ease((t - TM['caps'][-1][1]) / 0.4)
        cv2.line(fr, (300, 600), (780, 1150), (255, 90, 110), int(16 * k) + 1, L)
        paste(fr, text_layer('not pink!', 60, (255, 150, 170), FB), 540, 1210, k)
    header(fr, ST['label']); captions_for(fr, t, TM); return fr

random.seed(5)
FOOD = [(random.randint(60, 1020), random.randint(1285, 1370), random.random() < 0.5, random.random()*6) for _ in range(40)]
def food(fr, t, y_off=0):
    for x, y, shrimp, ph in FOOD:
        xx, yy = int(x + 25*math.sin(t + ph)), int(y + y_off + 10*math.sin(t*1.3 + ph))
        if shrimp:
            cv2.ellipse(fr, (xx, yy), (16, 8), 20, 0, 300, (255, 140, 90), 5, L)
        else:
            cv2.circle(fr, (xx, yy), 7, (120, 200, 90), -1, L)

def s2(t, TM):
    fr = BG.copy(); water(fr, 1250, t); food(fr, t)
    flamingo(fr, 430, 900, 1.15, PINK, dip=ease((t - 0.6) / 1.0))
    paste(fr, text_layer('algae', 44, (150, 230, 120), FB), 230, 1185, clamp((t - 1.2) / 0.4))
    paste(fr, text_layer('brine shrimp', 44, (255, 170, 120), FB), 820, 1185, clamp((t - 1.8) / 0.4))
    header(fr, ST['label']); captions_for(fr, t, TM); return fr

def carrot(fr, x, y, s):
    cv2.fillPoly(fr, [np.array([[x - 55*s, y - 140*s], [x + 55*s, y - 140*s], [x, y + 200*s]], np.int32)], (255, 140, 40), L)
    for i in range(4): cv2.line(fr, (int(x - 40*s + i*10*s), int(y - 60*s + i*60*s)), (int(x - 5*s + i*8*s), int(y - 55*s + i*60*s)), (210, 100, 20), max(2, int(5*s)), L)
    for a in (-30, 0, 30):
        cv2.ellipse(fr, (int(x + a*s), int(y - 190*s)), (int(14*s), int(55*s)), a, 0, 360, (90, 190, 80), -1, L)

def s3(t, TM):
    fr = BG.copy(); t2 = TM['caps'][-1][1]
    random.seed(9)
    for i in range(36):
        a = random.random()*6.28; r = 150 + 140*random.random()
        k = ease((t - 0.2 - i*0.03) / 0.6)
        x, y = 540 + math.cos(a + t*0.4)*r*k, 820 + math.sin(a + t*0.4)*r*k
        cv2.circle(fr, (int(x), int(y)), 12, (255, 150, 60) if i % 2 else (255, 110, 140), -1, L)
    pop(fr, text_layer('CAROTENOIDS', 96, (255, 190, 110), FB, stroke=6, scol=(60, 30, 10)), 540, 820, t, 0.5)
    if t > t2 - 0.1:
        k = back((t - t2) / 0.5); carrot(fr, 540, 1150, 0.9 * clamp(k, 0, 1.2))
    header(fr, ST['label']); captions_for(fr, t, TM); return fr

def feather(fr, cx, cy, fill, k=1.0):
    col = lerpc(PALE, PINK, fill)
    pts = [[cx + 110*k*math.sin(a)*(1 - 0.35*math.cos(a)), cy - 330*k*math.cos(a)] for a in np.linspace(0, 2*math.pi, 80)]
    cv2.fillPoly(fr, [np.array(pts, np.int32)], col, L)
    cv2.line(fr, (cx, int(cy + 380*k)), (cx, int(cy - 300*k)), (250, 245, 240), 8, L)
    for i in range(-5, 6):
        y = cy + i*50*k
        cv2.line(fr, (cx, int(y)), (int(cx - 90*k), int(y - 50*k)), lerpc(col, (255, 255, 255), 0.3), 3, L)
        cv2.line(fr, (cx, int(y)), (int(cx + 90*k), int(y - 50*k)), lerpc(col, (255, 255, 255), 0.3), 3, L)

def s4(t, TM):
    fr = BG.copy(); D = TM['dur']; fill = ease((t - 0.6) / (D - 1.5))
    for i in range(14):
        p = ((t * 0.7 + i / 14) % 1.0)
        x, y = lerp(120 + i*60, 540, p), lerp(1240, 820, p)
        if t > 0.4: cv2.circle(fr, (int(x), int(y)), 11, (255, 140, 80), -1, L)
    feather(fr, 540, 820, fill)
    cv2.rectangle(fr, (240, 1260), (840, 1300), (60, 60, 70), -1, L)
    cv2.rectangle(fr, (240, 1260), (240 + int(600*fill), 1300), PINK, -1, L)
    paste(fr, text_layer('pigment', 40, (230, 230, 230), FM), 540, 1225)
    header(fr, ST['label']); captions_for(fr, t, TM); return fr

def s5(t, TM):
    fr = BG.copy(); water(fr, 1250, t); fade = ease((t - 0.8) / 3.0)
    flamingo(fr, 290, 900, 0.85, PINK)
    flamingo(fr, 760, 900, 0.85, lerpc(PINK, PALE, fade))
    paste(fr, text_layer('carotenoids in food', 38, (255, 200, 150), FB), 290, 1195, clamp((t - 0.5) / 0.4))
    paste(fr, text_layer('no carotenoids', 38, (220, 220, 220), FB), 760, 1195, clamp((t - 0.8) / 0.4))
    header(fr, ST['label']); captions_for(fr, t, TM); return fr

def build(TM):
    return [s0, lambda t: s1(t, TM[1]), lambda t: s2(t, TM[2]), lambda t: s3(t, TM[3]),
            lambda t: s4(t, TM[4]), lambda t: s5(t, TM[5]), lambda t: end_card(t, BG)]
