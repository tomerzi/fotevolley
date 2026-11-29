"""Two directions only, as light: where the FACE looks (white beam) and where the KNEES point (gold beam).
usage: python dir_duo.py RALLY PLAYER FRAME [CLIP_START CLIP_END]"""
import os, sys, subprocess
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageChops
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import point_show as ps
from point_show import f, TEAM, NAME, COL
S = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'cache')
K = 2
W, H, VW, VH = 1920, 870, 1440, 810
BG, PANEL, LINE, WHITE, DIM, FAINT, INK = (9, 11, 17), (15, 18, 27), (40, 47, 64), (242, 245, 250), (150, 160, 180), (92, 101, 122), (12, 15, 22)
GOLD = (255, 186, 48)
cam = ps.cam


def P2(pts):
    pts = np.asarray(pts, float).reshape(-1, 3).copy(); pts[:, 2] = -pts[:, 2]; return cam.project(pts) * K


def seg(P, PL, fr, part, span=2):
    """direction averaged over a few frames so the beam does not flicker; origin from this frame"""
    g0 = P.bd.get((P.V2.get(fr), PL, part))
    if g0 is None: return None
    vs = []
    for g_ in range(fr - span, fr + span + 1):
        g = P.bd.get((P.V2.get(g_), PL, part))
        if g is not None: vs.append([g.fx.mean(), g.fy.mean()])
    v = np.mean(vs, 0); v = np.array([v[0], v[1], 0.]) / (np.linalg.norm(v) or 1)
    net = np.array([1. if g0.x.mean() < 8 else -1., 0., 0.])
    ang = float(np.degrees(np.arccos(np.clip(v @ net, -1, 1))))
    return dict(o=[np.array([r.ox, r.oy, r.oz]) for r in g0.itertuples()], v=v, ang=ang)


def beam(dl, dc, o, v, L, col, wide, t=0.0, chev=False, N=48):
    q = P2(o + np.linspace(0, L, N + 1)[:, None] * v); n = q[-1] - q[0]; u = n / (np.linalg.norm(n) + 1e-6); n = np.array([-u[1], u[0]])
    for k in range(N):
        t0, t1 = k / N, (k + 1) / N; a = (1 - t0) ** 1.5; w0, w1 = (3 + 9 * t0) * K * wide, (3 + 9 * t1) * K * wide     # widens like a torch
        dl.polygon([tuple(q[k] + n * w0), tuple(q[k + 1] + n * w1), tuple(q[k + 1] - n * w1), tuple(q[k] - n * w0)], fill=tuple(int(c * a) for c in col))
        dc.line([tuple(q[k]), tuple(q[k + 1])], fill=tuple(int(255 * a ** 0.7) for _ in range(3)), width=max(1, int((3.0 - 2.0 * t0) * K)))
    if chev:                                                 # chevrons that travel along the beam
        for j in range(5):
            s = ((j + t) / 5) % 1.0; a = np.sin(np.pi * s) ** 0.8; c = q[0] + (q[-1] - q[0]) * (0.12 + 0.8 * s); sz = (8 + 6 * s) * K
            pts = [tuple(c - u * sz * .8 + n * sz), tuple(c + u * sz * .5), tuple(c - u * sz * .8 - n * sz)]
            dc.line(pts, fill=tuple(int(v_ * a) for v_ in (255, 240, 200)), width=int(3 * K), joint='curve')
    return q[0], q[-1], u


def ring(dl, dc, c, r, col):
    dl.ellipse([c[0] - r * 1.5, c[1] - r * 1.5, c[0] + r * 1.5, c[1] + r * 1.5], fill=tuple(int(v * .55) for v in col))
    dc.ellipse([c[0] - r, c[1] - r, c[0] + r, c[1] + r], outline=(255, 255, 255), width=int(2.5 * K)); dc.ellipse([c[0] - 3 * K, c[1] - 3 * K, c[0] + 3 * K, c[1] + 3 * K], fill=(255, 255, 255))


def lit(P, PL, fr, t=0.0):
    base = Image.open(os.path.join(P.FD, f'{fr}.jpg')).convert('RGB'); b = P.box.loc[(fr, PL)]
    m = Image.new('L', base.size, 0); ImageDraw.Draw(m).ellipse([b.x1 - 300, b.y1 - 230, b.x2 + 300, b.y2 + 230], fill=255)
    grey = Image.eval(base.convert('L').convert('RGB'), lambda v: int(v * 0.36)); base = Image.composite(base, grey, m.filter(ImageFilter.GaussianBlur(80)))
    light = Image.new('RGB', (1920 * K, 1080 * K)); core = Image.new('RGB', (1920 * K, 1080 * K)); dl, dc = ImageDraw.Draw(light), ImageDraw.Draw(core)
    e, k = seg(P, PL, fr, 'eyes'), seg(P, PL, fr, 'knees'); tags = []
    if k:
        q = P2(k['o'])
        if len(q) > 1:
            dl.line([tuple(q[0]), tuple(q[1])], fill=GOLD, width=int(9 * K)); dc.line([tuple(q[0]), tuple(q[1])], fill=(255, 245, 215), width=int(2.5 * K))
        for c in q: ring(dl, dc, c, 11 * K, GOLD)
        s, en, u = beam(dl, dc, np.mean(k['o'], 0), k['v'], 1.8, GOLD, 1.9, t, chev=True); tags.append((en, u, 'KNEES', k['ang'], GOLD))
    if e:
        o = np.mean(e['o'], 0); s, en, u = beam(dl, dc, o, e['v'], 2.7, (235, 244, 255), 1.9); ring(dl, dc, s, 9 * K, (235, 244, 255)); tags.append((en, u, 'LOOKING', e['ang'], WHITE))
    small = lambda im: im.resize((1920, 1080), Image.LANCZOS)
    out = ImageChops.screen(base, Image.eval(small(light.filter(ImageFilter.GaussianBlur(26 * K))), lambda v: int(min(255, v * 1.7))))
    out = ImageChops.screen(out, small(light.filter(ImageFilter.GaussianBlur(7 * K)))); out = ImageChops.screen(out, Image.eval(small(light.filter(ImageFilter.GaussianBlur(1.5 * K))), lambda v: int(v * .6)))
    out = ImageChops.screen(out, small(core.filter(ImageFilter.GaussianBlur(2.5 * K)))); out = ImageChops.screen(out, small(core.filter(ImageFilter.GaussianBlur(0.5 * K))))
    d = ImageDraw.Draw(out, 'RGBA')
    for en, u, lab, ang, col in tags:
        x, y = (en + u * 16 * K) / K; fa, fb = f(13, True), f(24, True); num = f'{ang:.0f}°'; w = max(d.textlength(lab, font=fa), d.textlength(num, font=fb)) + 26
        x0 = x if u[0] >= 0 else x - w; y0 = y - 30
        d.rounded_rectangle((x0, y0, x0 + w, y0 + 60), 12, fill=(6, 8, 13, 205), outline=col + (235,), width=2)
        d.text((x0 + 13, y0 + 7), lab, font=fa, fill=col); d.text((x0 + 13, y0 + 25), num, font=fb, fill=WHITE)
    tc = COL[TEAM[PL]]; cx = (b.x1 + b.x2) / 2; w = d.textlength(NAME[PL], font=f(22, True))
    d.rounded_rectangle((cx - w / 2 - 14, b.y1 - 62, cx + w / 2 + 14, b.y1 - 24), 11, fill=tc + (240,)); d.text((cx - w / 2, b.y1 - 58), NAME[PL], font=f(22, True), fill=INK)
    return out, b, e, k


def word(a):
    return 'at the net' if a < 25 else 'half turned' if a < 65 else 'side-on to the net' if a < 115 else 'away from the net'


def compose(P, PL, fr, zc=None, t=0.0):
    img0, b, e, k = lit(P, PL, fr, t); tc = COL[TEAM[PL]]
    cx, cy = zc if zc else ((b.x1 + b.x2) / 2, (b.y1 + b.y2) / 2 - 10)
    zw = 940; zh = zw * VH / VW; cx = float(np.clip(cx, zw / 2, 1920 - zw / 2)); cy = float(np.clip(cy, zh / 2, 1080 - zh / 2))
    crop = img0.crop((int(cx - zw / 2), int(cy - zh / 2), int(cx + zw / 2), int(cy + zh / 2))).resize((VW, VH), Image.LANCZOS)
    img = Image.new('RGB', (W, H), BG); img.paste(crop, (0, 60)); d = ImageDraw.Draw(img, 'RGBA')
    d.rectangle([0, 0, W, 60], fill=(6, 8, 12)); d.text((28, 13), 'BODY DIRECTION', font=f(28, True), fill=WHITE)
    d.text((310, 21), 'white light = where he looks   ·   gold light = where his knees point', font=f(18), fill=DIM)
    d.rectangle([VW, 60, W, H], fill=PANEL); d.line([(VW, 60), (VW, H)], fill=LINE, width=2); X = VW + 36; XR = W - 36; y = 92
    d.text((X, y), NAME[PL].upper(), font=f(40, True), fill=tc); y += 76
    for lab, s, col in (('LOOKING', e, WHITE), ('KNEES', k, GOLD)):
        d.rounded_rectangle((X - 14, y, XR + 14, y + 118), 16, fill=(21, 25, 37), outline=LINE, width=1); d.rounded_rectangle((X - 14, y + 16, X - 8, y + 102), 3, fill=col)
        d.text((X + 8, y + 14), lab, font=f(15, True), fill=col)
        if s is None: d.text((X + 8, y + 50), 'not visible', font=f(22), fill=FAINT)
        else:
            d.text((X + 8, y + 34), f'{s["ang"]:.0f}°', font=f(54, True), fill=WHITE); d.text((X + 170, y + 50), word(s['ang']), font=f(19), fill=DIM); d.text((X + 170, y + 76), 'angle from the net', font=f(13), fill=FAINT)
        y += 136
    if e and k:                                                 # the one thing to remember: the gap between the two
        gap = float(np.degrees(np.arccos(np.clip(e['v'] @ k['v'], -1, 1)))); y += 8; d.text((X, y), 'HEAD vs KNEES', font=f(13, True), fill=DIM); y += 30
        ox, oy, R_ = X + 70, y + 128, 120; a0 = -90 - gap / 2
        for a, col in ((a0, WHITE), (a0 + gap, GOLD)):
            for j in range(30):
                r0, r1 = R_ * j / 30, R_ * (j + 1) / 30; al = int(255 * (1 - j / 30) ** 1.2); c, s_ = np.cos(np.radians(a)), np.sin(np.radians(a))
                d.line([(ox + 70 + r0 * c, oy + r0 * s_), (ox + 70 + r1 * c, oy + r1 * s_)], fill=col + (al,), width=int(4 + 8 * j / 30))
        d.arc([ox + 70 - 46, oy - 46, ox + 70 + 46, oy + 46], a0, a0 + gap, fill=DIM, width=2); d.ellipse([ox + 64, oy - 6, ox + 76, oy + 6], fill=WHITE)
        d.text((ox + 180, oy - 96), f'{gap:.0f}°', font=f(56, True), fill=WHITE); d.text((ox + 180, oy - 30), 'apart', font=f(19), fill=DIM); y = oy + 34
        msg = ('Head and legs point the same way', 'he is set and lined up') if gap < 25 else ('Head turned away from the legs', 'eyes follow the ball, legs hold the base') if gap < 70 else ('Strong twist', 'the legs go one way, the eyes another')
        d.text((X, y), msg[0], font=f(21, True), fill=WHITE); d.text((X, y + 30), msg[1], font=f(16), fill=DIM)
    return img, (cx, cy)


if __name__ == '__main__':
    R, PL, fr = int(sys.argv[1]), sys.argv[2], int(sys.argv[3]); P = ps.Point(R)
    img, zc = compose(P, PL, fr); img.save(os.path.join(S, f'dir_duo_{PL}.jpg'), quality=93)
    if len(sys.argv) > 5:
        a, b = int(sys.argv[4]), int(sys.argv[5]); out = os.path.join(S, f'dir_duo_{PL}.mp4'); i = 0
        ff = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', '25', '-i', '-', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '17', out], stdin=subprocess.PIPE)
        for g in range(a, b + 1):
            if (g, PL) not in P.box.index: continue
            for _ in range(3):
                im, _z = compose(P, PL, g, zc, t=i / 9); ff.stdin.write(im.tobytes()); i += 1
        ff.stdin.close(); ff.wait()
    print('ok')
