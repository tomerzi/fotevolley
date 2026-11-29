"""Short cut of the Design v12 rally films, made from the finished renders without drawing anything again.
The frame order of design_v12.build() is rebuilt from the rally plan, then only these frames are kept:
  opening card 0.8 s + fade, the rally once at full speed (analysis layers stay on, but no half speed),
  a 1.2 s freeze only on the key touches (attacks and the last touch), 0.4 s after the landing, summary card 2.4 s.
usage: python scripts/video/design_v12/shorten.py R [R ...]   ->  cache/match/pR.short.mp4 (960x540)
"""
import os, sys, subprocess
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import design_v12 as d

M = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'cache', 'match')


def keep_mask(R):
    P = d.ps.Point(R); st = d.plan(P); k = []
    k += [1] * 20 + [0] * 35 + [1] * 10
    tf = {int(t.frame): t for t in P.T.itertuples()}
    for fr in range(P.A, P.B + 1):
        s = st[fr]; n = 1 if (s['wt'] < 0.15 and s['wc'] < 0.15) else 2
        k += [1] + [0] * (n - 1)
        if fr in tf:
            t = tf[fr]; key = t.action == 'attack' or t.touch == P.LAST.touch
            k += ([1] * 8 + [1] * 30 + [0] * 65 + [1] * 8) if key else [0] * 66
        if fr == (P.LAND_F or P.B): k += [1] * 10 + [0] * 10
    k += [1] * 12 + [1] * 60 + [0] * 90
    return k


def run(R):
    src = f'{M}/p{R}.mp4'; out = f'{M}/p{R}.short.mp4'; k = keep_mask(R)
    n = int(subprocess.check_output(['ffprobe', '-v', 'error', '-count_packets', '-select_streams', 'v', '-show_entries', 'stream=nb_read_packets', '-of', 'csv=p=0', src]).split()[0].strip(b','))
    assert n == len(k), (R, n, len(k))
    iv = []; i = 0
    while i < len(k):
        if k[i]:
            j = i
            while j + 1 < len(k) and k[j + 1]: j += 1
            iv.append((i, j)); i = j + 1
        else: i += 1
    sel = '+'.join(f'between(n,{a},{b})' for a, b in iv)
    open(f'{M}/p{R}.sel', 'w').write(f"select='{sel}',setpts=N/25/TB,scale=960:540")
    subprocess.check_call(['ffmpeg', '-v', 'error', '-y', '-i', src, '-filter_script:v', f'{M}/p{R}.sel', '-c:v', 'libx264', '-crf', '27', '-preset', 'slow', '-pix_fmt', 'yuv420p',
                           '-r', '25', '-movflags', '+faststart', '-an', out])
    os.remove(f'{M}/p{R}.sel'); print(R, n, '->', sum(k), flush=True)


if __name__ == '__main__':
    for R in sys.argv[1:]: run(int(R))


def frame_times(R):
    """seconds into pR.short.mp4 at which each source frame of the rally first shows (same frame order as keep_mask)"""
    P = d.ps.Point(R); st = d.plan(P); out = 20 + 10                                     # opening card kept, fade kept
    tf = {int(t.frame): t for t in P.T.itertuples()}; times = []
    for fr in range(P.A, P.B + 1):
        s = st[fr]; times.append(round(out / 25, 2)); out += 1
        if fr in tf:
            t = tf[fr]; key = t.action == 'attack' or t.touch == P.LAST.touch
            out += (8 + 30 + 8) if key else 0
        if fr == (P.LAND_F or P.B): out += 10
    return P.A, times
