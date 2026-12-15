"""Render a Short:  python pipeline/render.py shorts/<slug> [still i:t ...]

shorts/<slug>/scenes.py must define  build(TM) -> list of scene functions fn(t)->frame
(one per entry in timing.json; the last should be lib.end_card) and MOOD ('bright'|'warm'|'dreamy').
Writes videos/<slug>.mp4.
"""
import sys, os, json, importlib.util, subprocess
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lib

def load(short_dir):
    spec = importlib.util.spec_from_file_location('scenes', os.path.join(short_dir, 'scenes.py'))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    TM = json.load(open(os.path.join(short_dir, 'timing.json')))
    return m, TM

TRANS = 0.22   # seconds of the zoom "punch" at the start of a new shot

def _punch(fn, enabled):
    """Incoming shot starts 7% zoomed in and settles — no sideways movement."""
    import cv2
    def g(t):
        fr = fn(t)
        if not enabled or t >= TRANS: return fr
        k = 1 + 0.07 * (1 - lib.ease(t / TRANS))
        h, w = fr.shape[:2]; ch, cw = int(h / k), int(w / k); y0, x0 = (h - ch) // 2, (w - cw) // 2
        return cv2.resize(fr[y0:y0 + ch, x0:x0 + cw], (w, h), interpolation=cv2.INTER_LINEAR)
    return g

def _one(args):
    short_dir, i = args
    m, TM = load(short_dir); fns = m.build(TM)
    same = getattr(m, 'SAME_VIEW', set())   # shot indexes that continue the previous shot's view (no punch)
    fn = fns[i]   # hard cuts; motion inside each shot carries the energy (a whole-frame zoom moved the header)
    lib.render_scene(fn, TM[i]['dur'], os.path.join(short_dir, f'part{i}.mp4'))
    return i

def main():
    d = sys.argv[1].rstrip('/'); slug = os.path.basename(d)
    m, TM = load(d)
    if len(sys.argv) > 2 and sys.argv[2] == 'still':
        from PIL import Image
        fns = m.build(TM)
        for spec in sys.argv[3:]:
            i, t = spec.split(':'); Image.fromarray(fns[int(i)](float(t))).save(f'{d}/still_{i}_{t}.png')
        return
    assert len(m.build(TM)) == len(TM), 'one scene function per timing entry'
    with ProcessPoolExecutor(2) as ex: list(ex.map(_one, [(d, i) for i in range(len(TM))]))
    D = round(sum(s['dur'] for s in TM), 3)
    mood = getattr(m, 'MOOD', 'bright'); seed = sum(map(ord, slug)) % 1000
    if mood == 'upbeat': lib.make_music_upbeat(f'{d}/music.wav', D, seed)
    else: lib.make_music(f'{d}/music.wav', D, mood, seed=seed)
    starts = [sum(s['dur'] for s in TM[:i]) for i in range(len(TM))]
    ev = [(starts[i] + (TM[i]['caps'][c][1] if isinstance(c, int) else c), kind) for i, c, kind in getattr(m, 'SFX', [])]
    lib.make_sfx(f'{d}/sfx.wav', D, ev)
    open(f'{d}/list.txt', 'w').write(''.join(f"file 'part{i}.mp4'\n" for i in range(len(TM))))
    run = lambda *a: subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', *a], check=True)
    run(*sum([['-i', f'{d}/vo{i}.wav'] for i in range(len(TM))], []), '-filter_complex', f'concat=n={len(TM)}:v=0:a=1', f'{d}/vo.wav')
    run('-f', 'concat', '-safe', '0', '-i', f'{d}/list.txt', '-c', 'copy', f'{d}/v.mp4')
    os.makedirs('videos', exist_ok=True)
    run('-i', f'{d}/v.mp4', '-i', f'{d}/vo.wav', '-i', f'{d}/music.wav', '-i', f'{d}/sfx.wav', '-filter_complex',
        '[1:a]aresample=44100,volume=1.6[v];[2:a]volume=' + str(getattr(m, 'MUSIC_VOL', 0.22)) + '[m];[3:a]volume=' + str(getattr(m, 'SFX_VOL', 0.5)) + '[s];[v][m][s]amix=inputs=3:duration=longest:normalize=0,loudnorm=I=-14:TP=-1.5:LRA=11[a]',
        '-map', '0:v', '-map', '[a]', '-c:v', 'copy', '-ar', '44100', '-c:a', 'aac', '-b:a', '192k', '-shortest', f'videos/{slug}.mp4')
    print('wrote', f'videos/{slug}.mp4', D, 's')

if __name__ == '__main__': main()
