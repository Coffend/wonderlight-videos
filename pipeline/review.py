"""Quality-check a rendered Short before it is posted.

    python3 pipeline/review.py videos/<slug>.mp4 [outdir]

Writes to outdir (default /tmp/review/<slug>/):
  sheet_XX.png   contact sheets: one frame every 0.5 s, timestamped (for reviewers to look at)
  cut_XX.png     frame-by-frame strips around every cut (1/30 s apart)
  flag_XX.png    frame strips around anything the automatic checks flagged
  report.json    automatic findings: sudden slides/jumps, flicker, black frames, loudness, silences
Exit code 0 always; read report.json["problems"] (empty list = automatic checks passed).
"""
import sys, os, json, subprocess, re
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont

FONT = "/usr/share/fonts/truetype/google-fonts/Poppins-Bold.ttf"


def frames(path, fps=30, width=270):
    cap = cv2.VideoCapture(path); out = []
    while True:
        ok, fr = cap.read()
        if not ok: break
        h = int(fr.shape[0] * width / fr.shape[1])
        out.append(cv2.cvtColor(cv2.resize(fr, (width, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))
    return out


def label(img, text):
    im = Image.fromarray(img); d = ImageDraw.Draw(im)
    d.rectangle((0, 0, 92, 26), fill=(0, 0, 0)); d.text((5, 2), text, font=ImageFont.truetype(FONT, 18), fill=(255, 255, 0))
    return np.array(im)


def strip(fs, idx, path, fps):
    idx = [i for i in idx if 0 <= i < len(fs)]
    if not idx: return
    ims = [label(fs[i], f'{i / fps:.2f}s') for i in idx]
    Image.fromarray(np.concatenate(ims, 1)).save(path)


def main():
    vid = sys.argv[1]; slug = os.path.splitext(os.path.basename(vid))[0]
    out = sys.argv[2] if len(sys.argv) > 2 else f'/tmp/review/{slug}'
    os.makedirs(out, exist_ok=True)
    for f in os.listdir(out): os.remove(os.path.join(out, f))
    fps = 30.0
    fs = frames(vid); n = len(fs); dur = n / fps
    gray = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY).astype(np.float32) for f in fs]
    diff = np.array([0.0] + [float(np.abs(gray[i] - gray[i - 1]).mean()) for i in range(1, n)])
    bright = np.array([g.mean() for g in gray])
    # cuts = big frame-to-frame change relative to the local norm
    med = np.median(diff[1:]) + 1e-6
    cuts = [i for i in range(1, n) if diff[i] > max(25, 6 * med)]
    near_cut = lambda i, w=3: any(abs(i - c) <= w for c in cuts)
    problems = []
    # sudden global slides (camera jumps sideways/up-down for a moment)
    # whole-picture motion per frame = median optical flow (ignores small moving things like bubbles)
    small = [cv2.resize(g, (135, int(g.shape[0] * 135 / g.shape[1]))).astype(np.uint8) for g in gray]
    shifts = [(0.0, 0.0)]
    for i in range(1, n):
        fl = cv2.calcOpticalFlowFarneback(small[i - 1], small[i], None, 0.5, 3, 15, 3, 5, 1.2, 0)
        shifts.append((float(np.median(fl[..., 0])) * 2, float(np.median(fl[..., 1])) * 2))
    S = np.array(shifts)
    for i in range(2, n - 1):
        if near_cut(i, 4): continue
        lo, hi = max(1, i - 6), min(n, i + 7)
        nb = np.concatenate([S[lo:i], S[i + 1:hi]])
        dev = np.abs(S[i] - np.median(nb, 0)).sum()
        # a glitch = a brief jump that breaks from the motion around it (steady motion is fine)
        if dev > 4:
            problems.append({'t': round(i / fps, 2), 'type': 'sudden-jump',
                             'detail': f'picture jumps {S[i][0]:+.1f},{S[i][1]:+.1f}px vs surrounding motion (270px-wide scale)'})
    for i in range(2, n - 1):
        if near_cut(i): continue
        if abs(bright[i] - bright[i - 1]) > 12 and abs(bright[i] - bright[i + 1]) > 12:
            problems.append({'t': round(i / fps, 2), 'type': 'flicker', 'detail': 'single-frame brightness spike'})
    for i in range(n):
        if bright[i] < 6:
            problems.append({'t': round(i / fps, 2), 'type': 'black-frame', 'detail': 'frame is almost black'})
    # audio
    a = subprocess.run(['ffmpeg', '-hide_banner', '-nostats', '-i', vid, '-af', 'ebur128=peak=true,silencedetect=n=-45dB:d=0.9', '-f', 'null', '-'],
                       capture_output=True, text=True).stderr
    lufs = re.findall(r'I:\s+(-?[\d.]+) LUFS', a); peak = re.findall(r'Peak:\s+(-?[\d.]+) dBFS', a)
    audio = {'integrated_lufs': float(lufs[-1]) if lufs else None, 'true_peak_dbfs': float(peak[-1]) if peak else None}
    if audio['integrated_lufs'] is not None and not (-17 <= audio['integrated_lufs'] <= -11):
        problems.append({'t': None, 'type': 'loudness', 'detail': f"loudness {audio['integrated_lufs']} LUFS (want about -14)"})
    if audio['true_peak_dbfs'] is not None and audio['true_peak_dbfs'] > -0.5:
        problems.append({'t': None, 'type': 'clipping', 'detail': f"true peak {audio['true_peak_dbfs']} dBFS"})
    for st, en in zip(re.findall(r'silence_start: ([\d.]+)', a), re.findall(r'silence_end: ([\d.]+)', a)):
        st, en = float(st), float(en)
        if st > 0.5 and en < dur - 0.5:
            problems.append({'t': round(st, 2), 'type': 'silence', 'detail': f'{en - st:.1f}s of silence mid-video'})
    # sheets for reviewers
    every = int(fps / 2); idx = list(range(0, n, every)); per = 12
    for k in range(0, len(idx), per):
        chunk = idx[k:k + per]
        ims = [label(fs[i], f'{i / fps:.1f}s') for i in chunk]
        while len(ims) % 6: ims.append(np.zeros_like(ims[0]))
        rows = [np.concatenate(ims[r:r + 6], 1) for r in range(0, len(ims), 6)]
        Image.fromarray(np.concatenate(rows, 0)).save(f'{out}/sheet_{k // per:02d}.png')
    for j, c in enumerate(cuts):
        strip(fs, range(c - 4, c + 5), f'{out}/cut_{j:02d}.png', fps)
    for j, p in enumerate(problems[:12]):
        if p['t'] is not None:
            c = int(p['t'] * fps); strip(fs, range(c - 4, c + 5), f'{out}/flag_{j:02d}.png', fps)
    rep = {'video': vid, 'duration_s': round(dur, 2), 'frames': n, 'cuts_s': [round(c / fps, 2) for c in cuts],
           'audio': audio, 'problems': problems, 'images': sorted(os.listdir(out))}
    json.dump(rep, open(f'{out}/report.json', 'w'), indent=1)
    print(json.dumps({k: rep[k] for k in ('duration_s', 'cuts_s', 'audio', 'problems')}, indent=1))


if __name__ == '__main__':
    main()
