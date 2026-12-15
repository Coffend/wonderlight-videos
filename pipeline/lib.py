"""Whyzzle Shorts drawing + assembly helpers.

Frames are RGB uint8 numpy arrays, 1080x1920, 30 fps. Draw shapes with cv2 (LINE_AA),
text with text_layer()/paste()/pop(). Every scene function is fn(t) -> frame.
"""
import math, os, re, json, random, subprocess
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont

W, H, FPS = 1080, 1920, 30
FONTS = "/usr/share/fonts/truetype/google-fonts/"
FB = FONTS + "Poppins-Bold.ttf"
FM = FONTS + "Poppins-Medium.ttf"
L = cv2.LINE_AA

# ---------- series styles (header label + palette) ----------
SERIES = {
    "how-it-works": {"label": "HOW IT WORKS", "bg": [(0, '#070f26'), (1, '#16295a')], "accent": '#4fb0ff'},
    "history":      {"label": "HISTORY'S WEIRDEST", "bg": [(0, '#1e140b'), (1, '#4a3320')], "accent": '#f0c27a'},
    "money":        {"label": "MONEY IN 60 SECONDS", "bg": [(0, '#06180f'), (1, '#0f3a26')], "accent": '#5fe39a'},
    "nature":       {"label": "NATURE'S WHY", "bg": [(0, '#0a1f14'), (1, '#1e4a2e')], "accent": '#9be36b'},
    "space":        {"label": "SPACE FACTS", "bg": [(0, '#05040f'), (1, '#1a1440')], "accent": '#b49bff'},
    "body":         {"label": "YOUR AMAZING BODY", "bg": [(0, '#1f0a14'), (1, '#4a1e33')], "accent": '#ff8fb1'},
}

def clamp(x, a=0, b=1): return max(a, min(b, x))
def ease(x): x = clamp(x); return 1 - (1 - x) ** 3
def back(x):
    x = clamp(x); c = 1.70158; return 1 + (c + 1) * (x - 1) ** 3 + c * (x - 1) ** 2
def lerp(a, b, t): return a + (b - a) * t
def lerpc(a, b, t): return tuple(int(lerp(a[i], b[i], t)) for i in range(3))
def hexc(h): h = h.lstrip('#'); return tuple(int(h[i:i+2], 16) for i in (0, 2, 4))

def gradient(stops):
    """Vertical gradient. stops = [(pos 0..1, '#hex'), ...]"""
    ys = np.linspace(0, 1, H); img = np.zeros((H, 3), np.float32)
    for c in range(3):
        img[:, c] = np.interp(ys, [s[0] for s in stops], [hexc(s[1])[c] for s in stops])
    return np.repeat(img[:, None, :], W, axis=1).astype(np.uint8)

def blend(a, b, t): return cv2.addWeighted(a, 1 - t, b, t, 0)

_tc = {}
def text_layer(s, size, color=(255, 255, 255), font=FB, stroke=0, scol=(0, 0, 0), maxw=920):
    """Wrapped, centered RGBA text image (cached)."""
    key = (s, size, color, font, stroke, scol, maxw)
    if key in _tc: return _tc[key]
    f = ImageFont.truetype(font, size)
    lines, cur = [], ''
    for w in s.split():
        t = (cur + ' ' + w).strip()
        if f.getlength(t) > maxw and cur: lines.append(cur); cur = w
        else: cur = t
    lines.append(cur)
    lh = int(size * 1.18)
    wd = int(max(f.getlength(l) for l in lines)) + stroke * 2 + 8
    ht = lh * len(lines) + stroke * 2 + 10
    im = Image.new('RGBA', (wd, ht), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    for i, l in enumerate(lines):
        d.text(((wd - f.getlength(l)) / 2, stroke + i * lh), l, font=f, fill=tuple(color) + (255,),
               stroke_width=stroke, stroke_fill=tuple(scol) + (255,))
    a = np.array(im); _tc[key] = a; return a

def paste(fr, rgba, cx, cy, op=1.0, sc=1.0):
    if op <= 0.01: return
    if abs(sc - 1) > 0.01:
        rgba = cv2.resize(rgba, (max(1, int(rgba.shape[1] * sc)), max(1, int(rgba.shape[0] * sc))))
    h, w = rgba.shape[:2]; x0, y0 = int(cx - w / 2), int(cy - h / 2)
    xa, ya, xb, yb = max(0, x0), max(0, y0), min(W, x0 + w), min(H, y0 + h)
    if xa >= xb or ya >= yb: return
    sub = rgba[ya - y0:yb - y0, xa - x0:xb - x0]
    a = sub[..., 3:4].astype(np.float32) / 255 * op
    roi = fr[ya:yb, xa:xb].astype(np.float32)
    fr[ya:yb, xa:xb] = (roi * (1 - a) + sub[..., :3] * a).astype(np.uint8)

def pop(fr, rgba, cx, cy, t, t0, dur=0.35, t1=None):
    """Pop-in at t0 (scale + fade); optional fade-out ending at t1."""
    if t < t0: return
    p = (t - t0) / dur; op = clamp(p * 1.6)
    if t1 is not None and t > t1 - 0.2: op *= clamp((t1 - t) / 0.2)
    paste(fr, rgba, cx, cy, op, lerp(0.8, 1.0, back(p)))

def _glow_sprite(r=60):
    s = r * 4; yy, xx = np.mgrid[-s:s, -s:s].astype(np.float32)
    return np.clip(1 - np.sqrt(xx ** 2 + yy ** 2) / s, 0, 1) ** 2.2
GLOW = _glow_sprite()

def add_glow(fr, cx, cy, radius, col, strength=0.8):
    size = int(radius * 8)
    if size < 4: return
    g = cv2.resize(GLOW, (size, size)); x0, y0 = int(cx - size / 2), int(cy - size / 2)
    xa, ya, xb, yb = max(0, x0), max(0, y0), min(W, x0 + size), min(H, y0 + size)
    if xa >= xb or ya >= yb: return
    sub = g[ya - y0:yb - y0, xa - x0:xb - x0][..., None] * strength
    roi = fr[ya:yb, xa:xb].astype(np.float32)
    fr[ya:yb, xa:xb] = np.clip(roi + sub * np.array(col, np.float32), 0, 255).astype(np.uint8)

def glow_circle(fr, cx, cy, r, col):
    if r < 1: return
    add_glow(fr, cx, cy, r, col, 0.9); cv2.circle(fr, (int(cx), int(cy)), int(r), col, -1, L)

def header(fr, label, op=1.0):
    pill = text_layer(label, 40, (255, 255, 255), FB); h, w = pill.shape[:2]
    ov = fr.copy()
    cv2.rectangle(ov, (540 - w // 2 - 34, 112), (540 + w // 2 + 34, 188), (0, 0, 0), -1, L)
    cv2.addWeighted(ov, 0.35 * op, fr, 1 - 0.35 * op, 0, fr)
    paste(fr, pill, 540, 152, op)

def caption(fr, s, t, t0, t1=None, col=(255, 255, 255)):
    """Bottom caption at y=1520 (safe from Shorts UI)."""
    pop(fr, text_layer(s, 66, col, FB, stroke=7, scol=(10, 12, 30)), 540, 1520, t, t0, 0.3, t1)

def captions_for(fr, t, scene_timing):
    cs = scene_timing['caps']
    for j, (c, t0, *_) in enumerate(cs):
        t1 = cs[j + 1][1] if j + 1 < len(cs) else None
        if c: caption(fr, c, t, t0, t1)

GROUND = 1180
def _hy(x):
    d = abs(x - 540); w = clamp((d - 120) / 160); w = w * w * (3 - 2 * w)
    return GROUND + w * (35 * math.sin(x / 150) + 14 * math.sin(x / 57) + 10)
HILLS = np.array([[x, int(_hy(x))] for x in range(0, 1081, 10)] + [[1080, 1920], [0, 1920]], np.int32)
HEAD = (540, 1034)
def person(fr, col, x=540, g=GROUND, s=1.0):
    P = lambda a, b: (int(x + a * s), int(g - b * s))
    cv2.line(fr, P(0, 60), P(-16, 4), col, int(13 * s), L); cv2.line(fr, P(0, 60), P(16, 4), col, int(13 * s), L)
    cv2.line(fr, P(-16, 4), P(-28, 4), col, int(11 * s), L); cv2.line(fr, P(16, 4), P(28, 4), col, int(11 * s), L)
    cv2.line(fr, P(0, 114), P(0, 58), col, int(22 * s), L)
    cv2.line(fr, P(0, 108), P(-22, 66), col, int(10 * s), L); cv2.line(fr, P(0, 108), P(22, 66), col, int(10 * s), L)
    cv2.circle(fr, P(0, 146), int(21 * s), col, -1, L)
def hills(fr, col=(12, 22, 40), with_person=True):
    cv2.fillPoly(fr, [HILLS], col, L)
    if with_person: person(fr, col)

def sparkle(fr, cx, cy, R, col):
    pts = [[cx + R * np.sign(math.cos(a)) * abs(math.cos(a)) ** 3, cy + R * np.sign(math.sin(a)) * abs(math.sin(a)) ** 3]
           for a in np.linspace(0, 2 * math.pi, 64, endpoint=False)]
    cv2.fillPoly(fr, [np.array(pts, np.int32)], col, L)

def end_card(t, bg):
    """Standard last scene: Follow Whyzzle."""
    fr = (bg.astype(np.uint16) * 6 // 10).astype(np.uint8)
    sparkle(fr, 540, 620, 90 * ease(t / 0.5), (255, 226, 160))
    pop(fr, text_layer('Follow', 68, (255, 255, 255), FB), 540, 780, t, 0.15)
    pop(fr, text_layer('WHYZZLE', 150, (255, 214, 140), FB, stroke=7, scol=(30, 20, 60), maxw=1060), 540, 915, t, 0.35)
    pop(fr, text_layer('for something new every day.', 56, (230, 230, 255), FM), 540, 1040, t, 0.6)
    return fr

# ---------- voice ----------
VOICE, SPEED = 'af_heart:0.55+af_bella:0.45', 1.13   # female, smooth, upbeat (blend of two Kokoro voices)
GAP = 0.2   # pause between caption chunks (s)

def _voice(k):
    if '+' not in VOICE and ':' not in VOICE: return VOICE
    st = 0
    for part in VOICE.split('+'):
        name, w = (part.split(':') + ['1'])[:2]; st = st + k.get_voice_style(name) * float(w)
    return st

def speak(k, text):
    """Kokoro reads 'Whyzzle' as 'whizzle'; force the right sound (why-zul)."""
    if 'whyzzle' in text.lower():
        ph = k.tokenizer.phonemize(re.sub('(?i)whyzzle', 'Wyzzle', text), 'en-us').replace('wˈɪzəl', 'wˈaɪzəl')
        a, _ = k.create(ph, voice=_voice(k), speed=SPEED, lang='en-us', is_phonemes=True)
    else:
        a, _ = k.create(text, voice=_voice(k), speed=SPEED, lang='en-us')
    return a

def make_voice(short_dir, model_dir='/tmp/kokoro'):
    """script.json: {"scenes": [[[caption, spoken], ...], ...]}  -> vo{i}.wav + timing.json"""
    import soundfile as sf
    from kokoro_onnx import Kokoro
    k = Kokoro(f'{model_dir}/kokoro-v1.0.int8.onnx', f'{model_dir}/voices-v1.0.bin')
    js = json.load(open(f'{short_dir}/script.json')); sc = js['scenes']; hold = js.get('hold', {})
    SR, out = 24000, []
    for si, chunks in enumerate(sc):
        t = 0.35 if si == 0 else 0.15
        parts, caps = [np.zeros(int(SR * t))], []
        for cap, say in chunks:
            a = speak(k, say or cap)
            caps.append([cap, round(t, 2), round(len(a) / SR, 2)]); parts += [a, np.zeros(int(SR * GAP))]
            t += len(a) / SR + GAP
        dur = max(t + 0.15, 2.6) + float(hold.get(str(si), 0))
        audio = np.concatenate(parts); audio = np.pad(audio, (0, int(SR * dur) - len(audio)))
        sf.write(f'{short_dir}/vo{si}.wav', audio, SR)
        out.append({'dur': round(dur, 3), 'caps': caps})
    json.dump(out, open(f'{short_dir}/timing.json', 'w'))
    return out

# ---------- music ----------
CHORDSETS = {
    'bright': [[48, 55, 64, 71], [45, 52, 60, 67], [41, 48, 57, 64], [43, 50, 59, 66]],
    'warm':   [[45, 52, 60, 64], [41, 48, 57, 60], [48, 55, 64, 67], [43, 50, 59, 62]],
    'dreamy': [[50, 57, 66, 69], [47, 54, 62, 66], [43, 50, 59, 62], [45, 52, 61, 64]],
}
def make_music(path, D, mood='bright', seed=0):
    import wave
    SR = 44100; t = np.arange(int(SR * D)) / SR; out = np.zeros_like(t)
    n = lambda m: 440 * 2 ** ((m - 69) / 12); chords = CHORDSETS[mood]; seg = 4.0
    rng = random.Random(seed); pat = [rng.choice([0, 1, 2, 3]) for _ in range(8)]
    for k in range(int(D / seg) + 1):
        c = chords[k % 4]; s0 = k * seg
        m = (t >= s0 - 0.5) & (t < s0 + seg + 0.8); tt = t[m] - s0
        env = np.clip(tt / 0.8 + 0.6, 0, 1) * np.clip((seg + 0.8 - tt) / 1.0, 0, 1)
        for note in c:
            for det in (-0.12, 0.12):
                f = n(note) + det
                out[m] += 0.05 * env * (np.sin(2 * np.pi * f * tt) + 0.25 * np.sin(4 * np.pi * f * tt))
        for j in range(16):
            st = s0 + j * 0.25; note = c[pat[j % 8]] + 12
            mm = (t >= st) & (t < st + 1.2); x = t[mm] - st
            out[mm] += 0.06 * np.exp(-x * 5) * np.sin(2 * np.pi * n(note) * x) * np.clip(x / 0.005, 0, 1)
    out *= np.clip((D - t) / 2.5, 0, 1) * np.clip(t / 0.3, 0, 1)
    out = out / np.abs(out).max() * 0.55; pcm = (out * 32767).astype(np.int16)
    with wave.open(path, 'wb') as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR); w.writeframes(np.stack([pcm, pcm], 1).tobytes())

# ---------- rendering ----------
def render_scene(fn, dur, out):
    tmp = out[:-4] + '.tmp.mp4'
    p = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}',
                          '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-crf', '20', '-preset', 'veryfast',
                          '-pix_fmt', 'yuv420p', tmp], stdin=subprocess.PIPE)
    for f in range(int(round(dur * FPS))): p.stdin.write(fn(f / FPS).tobytes())
    p.stdin.close()
    if p.wait() == 0: os.replace(tmp, out)
    else: raise RuntimeError('ffmpeg failed for ' + out)


# ---------- punchy style (3D low-poly look) ----------
def bounce(x):
    """Overshooting ease-out (squash & stretch feel)."""
    x = clamp(x); return 1 - math.cos(x * math.pi * 2.5) * math.exp(-5 * x) if x < 1 else 1.0

def wobble(t, t0, amp=0.12, freq=9, decay=6):
    """Scale multiplier that springs after an impact at t0."""
    if t < t0: return 1.0
    d = t - t0; return 1 + amp * math.sin(d * freq) * math.exp(-d * decay)

_DANGLE = {'a', 'an', 'the', 'and', 'or', 'but', 'of', 'to', 'in', 'on', 'at', 'by', 'for', 'with', 'like', 'than',
           'so', 'those', 'these', 'that', 'this', 'just', 'its', "it's", 'is', 'are', 'from', 'into', 'as', 'my', 'your', 'their'}

def _groups(text, max_words=3, max_chars=18):
    """Split caption text into 1–3 word groups at the most natural phrase breaks (best-scoring split):
    prefer breaking after punctuation, never end a group on a little word ('the', 'and', 'like'…),
    avoid lone short words."""
    ws = text.replace('…', ' ').split(); n = len(ws)
    def cost(i, j):                      # group = ws[i:j]
        g = ws[i:j]; txt = ' '.join(g)
        if len(g) > max_words or (len(txt) > max_chars and len(g) > 1): return 1e9
        c = 1.0
        last = g[-1]
        if j < n:
            if last[-1] in ',.:!?;': c -= 1.5
            elif last.lower().strip(',.:!?') in _DANGLE: c += 6
            else: c += 1.0
        if len(g) == 1 and len(g[0]) < 7: c += 2.5
        for w in g[:-1]:
            if w[-1] in '.:!?;': c += 4     # don't run across a sentence break
            elif w[-1] == ',': c += 1.5
        return c
    best = [0.0] + [1e18] * n; prev = [0] * (n + 1)
    for j in range(1, n + 1):
        for i in range(max(0, j - max_words), j):
            v = best[i] + cost(i, j)
            if v < best[j]: best[j], prev[j] = v, i
    out, j = [], n
    while j > 0: out.insert(0, ws[prev[j]:j]); j = prev[j]
    return out

_kc = {}
def _kc_layer(words, n, size, hi):
    """Group of words laid out once; first n-1 white, nth highlighted, rest hidden."""
    key = (tuple(words), n, size, hi)
    if key in _kc: return _kc[key]
    f = ImageFont.truetype(FB, size); sw = 9; sp = f.getlength(' ')
    widths = [f.getlength(w) for w in words]; total = sum(widths) + sp * (len(words) - 1)
    im = Image.new('RGBA', (int(total) + 2 * sw + 8, int(size * 1.3) + 2 * sw), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    x = sw
    for i, w in enumerate(words):
        if i < n:
            d.text((x, sw), w, font=f, fill=(hi if i == n - 1 else (255, 255, 255)) + (255,), stroke_width=sw, stroke_fill=(15, 15, 30, 255))
        x += widths[i] + sp
    a = np.array(im)
    sh = cv2.GaussianBlur(a[:, :, 3], (0, 0), 9).astype(np.float32) * 0.55   # soft shadow for light backgrounds
    out = np.zeros_like(a); al = a[:, :, 3:4].astype(np.float32) / 255
    out[:, :, :3] = (a[:, :, :3] * al).astype(np.uint8)
    out[:, :, 3] = np.clip(a[:, :, 3] + sh * (1 - al[:, :, 0]), 0, 255).astype(np.uint8)
    _kc[key] = out; return out

def kinetic_captions(fr, t, scene_timing, y=1470, size=86, hi=(255, 214, 80)):
    """Word-by-word captions: 1–3 big words at a time, newest word highlighted.
    Word times are spread over each chunk's spoken duration by word length."""
    caps = scene_timing['caps']; last_real = max([j for j, c in enumerate(caps) if c[0]] or [-1])
    for ci, (c, t0, *rest) in enumerate(caps):
        if not c: continue
        dur = rest[0] if rest else 2.0
        groups = _groups(c); words = [w for g in groups for w in g]
        wts = np.array([len(w) + 2 for w in words], float)
        starts = t0 + np.concatenate([[0], np.cumsum(wts)[:-1]]) / wts.sum() * dur
        k = 0
        for g in groups:
            g0 = starts[k]
            if k + len(g) < len(words): g1 = starts[k + len(g)]
            elif ci == last_real: g1 = scene_timing.get('dur', 99)      # last words stay until the cut
            else: g1 = caps[ci + 1][1] if ci + 1 < len(caps) else t0 + dur + 0.25
            if g0 <= t < g1:
                n = sum(1 for j in range(len(g)) if starts[k + j] <= t)
                sc = lerp(1.12, 1.0, ease((t - starts[k + n - 1]) / 0.12)) if n == 1 else 1.0
                paste(fr, _kc_layer(g, n, size, hi), 540, y, 1.0, sc)
            k += len(g)

def make_music_upbeat(path, D, seed=0, bpm=112):
    """Catchy, bright backing track: kick/clap/hats, bass, pluck hook, pads."""
    import wave
    SR = 44100; N = int(SR * D); out = np.zeros(N, np.float32); rng = random.Random(seed)
    beat = 60 / bpm; n2f = lambda m: 440 * 2 ** ((m - 69) / 12)
    keys = [[0, 7, 9, 5], [0, 5, 9, 7], [9, 5, 0, 7]]; prog = keys[seed % 3]; root = 57 + rng.choice([0, 2, 3, 5])
    scale = [0, 2, 4, 7, 9, 12, 14]
    hook = [rng.choice(scale) for _ in range(8)]
    def add(sig, at):
        i = int(at * SR); j = min(N, i + len(sig))
        if i < N: out[i:j] += sig[:j - i]
    tt = lambda d: np.arange(int(SR * d)) / SR
    x = tt(0.35); kick = (np.sin(2 * np.pi * (50 + 120 * np.exp(-x * 30)) * x) * np.exp(-x * 9)).astype(np.float32) * 0.9
    x = tt(0.2); clap = (np.random.default_rng(1).uniform(-1, 1, len(x)) * np.exp(-x * 25)).astype(np.float32) * 0.35
    x = tt(0.05); hat = (np.random.default_rng(2).uniform(-1, 1, len(x)) * np.exp(-x * 90)).astype(np.float32) * 0.12
    nb = int(D / beat) + 1
    for b in range(nb):
        t0 = b * beat; bar = b // 4; ch = prog[bar % 4]
        if t0 > 0.2: add(kick, t0)
        if b % 2 == 1: add(clap, t0)
        add(hat, t0 + beat / 2); add(hat * 0.6, t0)
        x = tt(beat * 0.9); f = n2f(root - 12 + ch)
        bass = (np.sign(np.sin(2 * np.pi * f * x)) * 0.5 + np.sin(2 * np.pi * f * x)) * np.exp(-x * 4) * 0.13
        add(bass.astype(np.float32), t0 + (beat / 2 if b % 4 == 3 else 0))
        for half in (0, 1):
            note = root + 12 + ch + hook[(b * 2 + half) % 8]; x = tt(0.3)
            pl = (np.sin(2 * np.pi * n2f(note) * x) + 0.3 * np.sin(4 * np.pi * n2f(note) * x)) * np.exp(-x * 12) * 0.09
            if (b * 2 + half) % 3 != 2: add(pl.astype(np.float32), t0 + half * beat / 2)
        if b % 4 == 0:
            x = tt(beat * 4); env = np.minimum(x / 0.3, 1) * np.exp(-x * 0.5)
            pad = sum(np.sin(2 * np.pi * n2f(root + ch + iv) * x) for iv in (0, 4, 7)) * env * 0.035
            add(pad.astype(np.float32), t0)
    tv = np.arange(N) / SR; out *= np.clip((D - tv) / 1.5, 0, 1) * np.clip(tv / 0.03, 0, 1)
    out = np.tanh(out * 1.4); out = out / np.abs(out).max() * 0.6
    pcm = (out * 32767).astype(np.int16)
    with wave.open(path, 'wb') as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR); w.writeframes(np.stack([pcm, pcm], 1).tobytes())


def make_sfx(path, D, events):
    """events: [(time_s, 'boom'|'whoosh'|'pop')] -> one stereo wav the length of the video."""
    import wave
    SR = 44100; N = int(SR * D); out = np.zeros(N, np.float32); rng = np.random.default_rng(7)
    for at, kind in events:
        if kind == 'boom':
            x = np.arange(int(SR * 2.2)) / SR
            low = np.sin(2 * np.pi * (38 + 40 * np.exp(-x * 6)) * x) * np.exp(-x * 2.2)
            nz = rng.normal(0, 1, len(x)).astype(np.float32); nz = np.convolve(nz, np.ones(60) / 60, 'same') * 6
            sig = (low * 0.9 + nz * np.exp(-x * 3.5) * 0.5) * np.minimum(x / 0.005, 1)
        elif kind == 'whoosh':
            x = np.arange(int(SR * 0.5)) / SR; nz = rng.normal(0, 1, len(x)); nz = np.convolve(nz, np.ones(25) / 25, 'same') * 4
            sig = nz * np.sin(np.pi * x / 0.5) ** 2 * 0.35
        else:
            x = np.arange(int(SR * 0.15)) / SR; sig = np.sin(2 * np.pi * (600 - 2500 * x) * x) * np.exp(-x * 40) * 0.4
        i = int(at * SR); j = min(N, i + len(sig)); out[i:j] += sig[:j - i].astype(np.float32)
    out = np.tanh(out * 1.2) * 0.8; pcm = (out * 32767).astype(np.int16)
    with wave.open(path, 'wb') as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR); w.writeframes(np.stack([pcm, pcm], 1).tobytes())
