"""Design 1 (עיצוב 1): presentation video of footvolley points with all the collected data drawn on the play.

Video (left): the 9 fixed squares of each half; the square each player stands in tinted softly in his team colour
(blue Israel, green Brazil); a dashed line from every player to the net with the distance; a white beam from the
head = where the eyes look; two rings on the knees and an arrow = where the knees point (directions from dirs_v3.py);
the number next to a beam = degrees away from straight at the net. The video pauses at every touch and every layer
stays on.  Panel (right): top-down court with each player's coverage circle (reach = flight time x 1.8 m/s),
covered m2 and % per team, a table of all four players (square, eyes, knees, distance to the net) and a legend.
Strip (bottom): what is on screen now, the touches of the point, and the last touch with a zoom and its numbers.

usage (from the repo root):
  python scripts/video/design1/design1.py OUT.mp4 51 52          # one or more rally numbers
  python scripts/video/design1/design1.py --preview 51 11686 t   # one frame (t = paused at a touch) -> cache/
Needs video/main_camera_clean_v3.mp4 and data/pose/sapiens2/sapiens2_pose_v3_00000-13494.csv (git LFS)."""
import os, sys, subprocess
import numpy as np, pandas as pd
from PIL import Image, ImageDraw, ImageFilter, ImageChops
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import point_show as ps, point_layers as pl, point_smart as sm, dir_duo as dd, dirs_v3 as dv
dd.seg = dv.seg      # face and knee directions from the Sapiens pose with anatomy-fixed front/back
from point_show import f, P2, pill, arrow, clip_disc, TEAM, NAME, COL, ISR, BRA, RED, GREEN, K
from point_layers import W, H, VW, VH, BG, PANEL, CARD, LINE, WHITE, DIM, FAINT, INK, fmt

S = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'cache')
PART = [('eyes', 'EYES', (255, 255, 255), 1.6), ('shoulders', 'SHOULDERS', (255, 92, 168), 1.35), ('knees', 'KNEES', (255, 159, 67), 1.1), ('feet', 'FEET', (46, 213, 115), 0.9)]
STD_T = 1.0     # seconds: standard reach shown when no attack is in the air
G3 = 8 / 3


def square_of(x, y):
    if not (0 <= x <= 16 and 0 <= y <= 8): return None
    s = 'L' if x < 8 else 'R'; c = min(int((x - (0 if s == 'L' else 8)) // G3), 2); r = min(int(y // G3), 2)
    x0 = (0 if s == 'L' else 8) + c * G3; y0 = r * G3
    return f'{s}{r * 3 + c + 1}', (x0, y0, x0 + G3, y0 + G3)


def reach_now(P, fr, st):
    """radius and reference frame of the coverage to draw for each team right now"""
    out = {}
    for team in ('ISR', 'BRA'):
        c = st['cov']
        if c and c['team'] == team: out[team] = (c['r'], c['at'], True)
        else: out[team] = (sm.MOVE_SPEED * STD_T, fr, False)
    return out


def cover(P, team, r, at):
    pl_ = [p for p in TEAM if TEAM[p] == team and P.xy(at, p)]
    if not pl_: return None
    left = np.mean([P.xy(at, p)[0] for p in pl_]) < 8; x0, x1 = (0, 8) if left else (8, 16)
    cells = P.cells[(P.cells[:, 0] >= x0) & (P.cells[:, 0] < x1)]
    dist = np.min(np.stack([np.hypot(cells[:, 0] - P.xy(at, p)[0], cells[:, 1] - P.xy(at, p)[1]) for p in pl_]), 0)
    cov = dist <= r
    return dict(players=pl_, x0=x0, x1=x1, unc=cells[~cov], area=cov.sum() * 0.0625, pct=100 * cov.mean())


COL['ISR'] = (91, 157, 255); COL['BRA'] = (61, 220, 151); ISR, BRA = COL['ISR'], COL['BRA']; pl.ISR, pl.BRA = ISR, BRA
DARK = (11, 14, 20)


def dotted(d, q, col, step, r):
    """dots along a closed outline"""
    q = np.r_[q, q[:1]]; seg = np.hypot(*np.diff(q, axis=0).T); cum = np.r_[0, np.cumsum(seg)]
    for t in np.arange(0, cum[-1], step):
        i = min(np.searchsorted(cum, t, side='right') - 1, len(seg) - 1); c = q[i] + (q[i + 1] - q[i]) * ((t - cum[i]) / (seg[i] or 1))
        d.ellipse([c[0] - r, c[1] - r, c[0] + r, c[1] + r], fill=col)


def chip(d, cx, top, parts, bg, pad=9, h=30, dot=None):
    """small tag centred on cx: optional team dot, then (text, font, colour) parts; K-scaled inputs"""
    w = sum(d.textlength(t, font=fo) for t, fo, _ in parts) + pad * 2 * K + (18 * K if dot else 0); x = cx - w / 2
    d.rounded_rectangle((x, top, x + w, top + h * K), 7 * K, fill=bg); x += pad * K
    if dot: d.ellipse([x, top + h * K / 2 - 5 * K, x + 10 * K, top + h * K / 2 + 5 * K], fill=dot, outline=DARK + (255,), width=K); x += 18 * K
    for t, fo, colr in parts: d.text((x, top + (h * K - fo.size * 1.22) / 2), t, font=fo, fill=colr); x += d.textlength(t, font=fo)


def video(P, fr, st, touch=None):
    src = Image.open(os.path.join(P.FD, f'{fr}.jpg')).convert('RGB')
    base = Image.blend(src.convert('L').convert('RGB'), src, 0.8).point(lambda v: int(v * 0.78)).convert('RGBA')   # calmer picture so the marks read
    ov = Image.new('RGBA', (1920 * K, 1080 * K)); d = ImageDraw.Draw(ov, 'RGBA'); f2 = P.V2.get(fr)
    xy = {p: P.xy(fr, p) for p in TEAM}; who = touch.player if touch is not None else st['arrows']
    lay = Image.new('RGBA', ov.size); dl_ = ImageDraw.Draw(lay, 'RGBA')
    for p in TEAM:                                    # the square each player stands in: a soft wash of his team colour
        if xy[p] and square_of(*xy[p]) and (fr, p) in P.box.index:
            _, (a, b, c_, e) = square_of(*xy[p]); q = P2([[a, b, 0], [c_, b, 0], [c_, e, 0], [a, e, 0]])
            dl_.polygon([tuple(v) for v in q], fill=COL[TEAM[p]] + (30,))
    ov.alpha_composite(lay); d = ImageDraw.Draw(ov, 'RGBA')
    # ---- the 9 squares of each half: fixed white grid with every name
    for xx in (G3, 2 * G3, 8 + G3, 8 + 2 * G3):
        d.line([tuple(v) for v in P2([[xx, 0, 0], [xx, 8, 0]])], fill=(255, 255, 255, 175), width=2 * K)
    for yy in (G3, 2 * G3):
        d.line([tuple(v) for v in P2([[0, yy, 0], [16, yy, 0]])], fill=(255, 255, 255, 175), width=2 * K)
    d.line([tuple(v) for v in P2([[8, 0, 0], [8, 8, 0]])], fill=(255, 255, 255, 255), width=3 * K)
    fo = f(15 * K, True)
    for side, bx in (('L', 0), ('R', 8)):
        for ci in range(3):
            for ri in range(3):
                nm = f'{side}{ri * 3 + ci + 1}'; cen = P2([[bx + (ci + .5) * G3, (ri + .5) * G3, 0]])[0]; w = d.textlength(nm, font=fo)
                d.text((cen[0] - w / 2, cen[1] - 9 * K), nm, font=fo, fill=(255, 255, 255, 215), stroke_width=2 * K, stroke_fill=DARK + (140,))
    c = st['cov']
    if c:
        cd = sm.cov_data(P, c)
        if cd and c['target']:
            tq = P2([[*c['target'], 0]])[0]; col = (255, 255, 255, 255) if cd['target_in'] else RED + (255,)
            d.ellipse([tq[0] - 20 * K, tq[1] - 11 * K, tq[0] + 20 * K, tq[1] + 11 * K], outline=col, width=4 * K)
            chip(d, tq[0], tq[1] + 16 * K, [('ball arrives here' + ('' if cd['target_in'] else ': open ground'), f(14 * K, True), WHITE + (255,))], DARK + (225,), h=26)
    for p in TEAM:                                    # distance of every player to the net: thin dashed line on the sand
        if not (xy[p] and (fr, p) in P.box.index): continue
        x, y = xy[p]; q = P2([[x, y, 0], [8, y, 0]]); act = p == who; n_ = 16
        for k in range(n_):
            a = q[0] + (q[1] - q[0]) * k / n_; b = q[0] + (q[1] - q[0]) * (k + .5) / n_
            d.line([tuple(a), tuple(b)], fill=(255, 255, 255, 230 if act else 150), width=(2 if act else 1) * K)
        d.line([(q[1][0], q[1][1] - 7 * K), (q[1][0], q[1][1] + 7 * K)], fill=(255, 255, 255, 230 if act else 150), width=2 * K)
        m = q[0] + (q[1] - q[0]) * .5
        chip(d, m[0], m[1] + 5 * K, [(f'{abs(8 - x):.1f} m', f((15 if act else 13) * K, True), WHITE + (255,)), (' to net' if act else '', f(12 * K), (190, 198, 212, 255))], DARK + (215 if act else 185,), pad=7, h=24 if act else 21)
    for p in TEAM:      # name tags: dark chip, team dot, name, square (the active player gets a white chip)
        if (fr, p) in P.box.index:
            b = P.box.loc[(fr, p)]; sq = square_of(*xy[p])[0] if xy[p] and square_of(*xy[p]) else 'out'; act = p == who
            fg = DARK + (255,) if act else WHITE + (255,); sub = (70, 78, 96, 255) if act else (176, 186, 204, 255)
            chip(d, (b.x1 + b.x2) / 2 * K, b.y1 * K - 44 * K, [(NAME[p] + '  ', f((19 if act else 17) * K, True), fg), (sq, f((17 if act else 15) * K, True), sub)], (242, 244, 248, 245) if act else DARK + (220,), h=32 if act else 28, dot=COL[TEAM[p]] + (255,))
    pl.ball(d, P, fr, label=False)
    if P.LAND and P.LAND_F and fr >= P.LAND_F:
        L = P2([[*P.LAND, 0]])[0]
        for s_ in (1, -1): d.line([(L[0] - 26 * K, L[1] - 13 * K * s_), (L[0] + 26 * K, L[1] + 13 * K * s_)], fill=RED + (255,), width=7 * K)
    base.alpha_composite(ov.resize((1920, 1080), Image.LANCZOS)); out = base.convert('RGB')
    out = duo(out, P, who, fr)
    return out.resize((VW, VH), Image.LANCZOS)


def duo(out, P, who, fr):
    """eyes = a fading white beam from the head; knees = a ring on each knee, a bar between them and one solid arrow"""
    light = Image.new('RGB', (1920 * K, 1080 * K)); core = Image.new('RGB', (1920 * K, 1080 * K)); dl, dc = ImageDraw.Draw(light), ImageDraw.Draw(core)
    crisp = Image.new('RGBA', (1920 * K, 1080 * K)); dk = ImageDraw.Draw(crisp, 'RGBA'); tags = []
    for p in TEAM:
        if (fr, p) not in P.box.index: continue
        e, k = dd.seg(P, p, fr, 'eyes'), dd.seg(P, p, fr, 'knees'); big = p == who; m = 1.0 if big else 0.7; al = 255 if big else 215
        if e:
            s, en, u = dd.beam(dl, dc, np.mean(e['o'], 0), e['v'], 2.6 * m, (235, 244, 255), 1.7 * m); dd.ring(dl, dc, s, 8 * K * m, (235, 244, 255))
            if big: tags.append((en, u, 'EYES LOOK', e['ang'], 'eye'))
        if k:
            q = dd.P2(k['o']); mid = np.mean(k['o'], 0); t = dd.P2([mid, mid + k['v'] * 1.05 * m]); u = (t[1] - t[0]) / (np.linalg.norm(t[1] - t[0]) + 1e-6); n = np.array([-u[1], u[0]]); w = (6 if big else 4) * K; hs = w * 2.6
            head = [tuple(t[1]), tuple(t[1] - u * hs * 1.5 + n * hs * .8), tuple(t[1] - u * hs * 1.5 - n * hs * .8)]
            for colr, extra in ((DARK + (170,), 4 * K), ((255, 255, 255, al), 0)):
                if len(q) > 1: dk.line([tuple(q[0]), tuple(q[1])], fill=colr, width=int(w + extra))
                dk.line([tuple(t[0]), tuple(t[1] - u * hs)], fill=colr, width=int(w + extra))
                if extra: dk.polygon([tuple(np.array(h_) + (np.array(h_) - (t[1] - u * hs)) * 0.18) for h_ in head], fill=colr)
                else: dk.polygon(head, fill=colr)
            rr = (8 if big else 6) * K
            for c in q: dk.ellipse([c[0] - rr, c[1] - rr, c[0] + rr, c[1] + rr], fill=DARK + (255,), outline=(255, 255, 255, al), width=int(2.5 * K))
            if big: tags.append((t[1], u, 'KNEES POINT', k['ang'], 'knee'))
    small = lambda im: im.resize((1920, 1080), Image.LANCZOS)
    out = ImageChops.screen(out, Image.eval(small(light.filter(ImageFilter.GaussianBlur(22 * K))), lambda v: int(min(255, v * 1.5))))
    out = ImageChops.screen(out, small(light.filter(ImageFilter.GaussianBlur(6 * K)))); out = ImageChops.screen(out, Image.eval(small(light.filter(ImageFilter.GaussianBlur(1.5 * K))), lambda v: int(v * .6)))
    out = ImageChops.screen(out, small(core.filter(ImageFilter.GaussianBlur(2.5 * K)))); out = ImageChops.screen(out, small(core.filter(ImageFilter.GaussianBlur(0.5 * K))))
    out = Image.alpha_composite(out.convert('RGBA'), small(crisp)).convert('RGB'); d = ImageDraw.Draw(out, 'RGBA')
    placed = []
    for en, u, lab, ang, kind in tags:
        x, y = (en + u * 16 * K) / K; fa, fb, fc = f(13, True), f(28, True), f(13); num = f'{ang:.0f}°'
        w = 48 + max(d.textlength(lab, font=fa), d.textlength(num, font=fb) + 8 + d.textlength('from the net', font=fc)) + 16
        x0 = float(np.clip(x if u[0] >= 0 else x - w, 6, 1914 - w)); y0 = float(np.clip(y - 32, 6, 1080 - 70))
        for (px0, py0, px1, py1) in placed:                     # keep the two labels apart
            if x0 < px1 + 8 and x0 + w > px0 - 8 and y0 < py1 + 8 and y0 + 64 > py0 - 8:
                y0 = py1 + 10 if py1 + 10 + 64 <= 1074 else py0 - 74
        placed.append((x0, y0, x0 + w, y0 + 64))
        d.rounded_rectangle((x0, y0, x0 + w, y0 + 64), 10, fill=DARK + (230,), outline=(242, 244, 248, 255), width=2)
        ix, iy = x0 + 12, y0 + 32
        if kind == 'eye':
            for j in range(12): d.line([(ix + 2 + j * 2.2, iy), (ix + 4.2 + j * 2.2, iy)], fill=(242, 244, 248, int(255 * (1 - j / 12))), width=6)
            d.ellipse([ix - 3, iy - 6, ix + 9, iy + 6], fill=DARK, outline=(242, 244, 248), width=2)
        else:
            d.line([(ix + 3, iy - 10), (ix + 3, iy + 10)], fill=(242, 244, 248), width=3); d.line([(ix + 3, iy), (ix + 24, iy)], fill=(242, 244, 248), width=3); d.polygon([(ix + 30, iy), (ix + 20, iy - 7), (ix + 20, iy + 7)], fill=(242, 244, 248))
            for yy in (iy - 10, iy + 10): d.ellipse([ix - 2, yy - 5, ix + 8, yy + 5], fill=DARK, outline=(242, 244, 248), width=2)
        d.text((x0 + 52, y0 + 8), lab, font=fa, fill=(180, 189, 206)); d.text((x0 + 52, y0 + 25), num, font=fb, fill=WHITE); d.text((x0 + 60 + d.textlength(num, font=fb), y0 + 40), 'from the net', font=fc, fill=(180, 189, 206))
    return out


def court_panel(d, P, fr, st, X, y):
    """top-down court with the 9 squares, the players, their squares and the coverage; returns y below it"""
    w, h = 420, 210; x = X
    d.rounded_rectangle((x - 10, y - 10, x + w + 10, y + h + 10), 8, fill=(26, 32, 48))
    c = lambda X_, Y_: (x + X_ / 16 * w, y + Y_ / 8 * h)
    rn = reach_now(P, fr, st); stats = {}
    for team in ('ISR', 'BRA'):
        r, at, live = rn[team]; cv = cover(P, team, r, at)
        if not cv: continue
        stats[team] = (cv, r, live)
        for p in cv['players']:
            poly = clip_disc(*P.xy(at, p), r, cv['x0'], cv['x1']); d.polygon([c(*v) for v in poly], fill=COL[team] + (70,), outline=COL[team])
    for i in range(1, 6):
        d.line([c(i * G3, 0), c(i * G3, 8)], fill=(120, 132, 158, 120), width=1)
    for j in (1, 2): d.line([c(0, j * G3), c(16, j * G3)], fill=(120, 132, 158, 120), width=1)
    for i in range(6):
        for j in range(3):
            n = ('L' if i < 3 else 'R') + str(j * 3 + i % 3 + 1); cx, cy = c((i + .5) * G3, (j + .5) * G3)
            d.text((cx - 9, cy - 8), n, font=f(13, True), fill=(126, 138, 162))
    d.rectangle((x, y, x + w, y + h), outline=(255, 255, 255), width=2); d.line([(x + w / 2, y - 6), (x + w / 2, y + h + 6)], fill=(255, 255, 255), width=4)
    for p in TEAM:
        if P.xy(fr, p):
            px, py = c(*np.clip(P.xy(fr, p), [-.4, -.4], [16.4, 8.4])); d.ellipse([px - 11, py - 11, px + 11, py + 11], fill=COL[TEAM[p]], outline=INK, width=2)
            d.text((px - 5, py - 9), NAME[p][0], font=f(15, True), fill=INK)
    y += h + 22
    for team in ('ISR', 'BRA'):
        if team not in stats: continue
        cv, r, live = stats[team]
        d.text((X, y), 'Israel' if team == 'ISR' else 'Brazil', font=f(17, True), fill=COL[team])
        d.text((X + 86, y), 'covers', font=f(15), fill=DIM)
        d.text((X + 146, y - 3), f"{cv['area']:.0f} m²", font=f(21, True), fill=WHITE)
        d.text((X + 232, y), f"= {cv['pct']:.0f}% of its half", font=f(15), fill=DIM)
        d.text((X + 376, y + 1), f'r {r:.1f} m', font=f(13, True), fill=GREEN if live else FAINT); y += 30
    d.text((X, y), 'reach radius: time the attack is in the air × 1.8 m/s; with no attack, 1 s', font=f(11), fill=FAINT)
    return y + 22


def compass(d, P, fr, p, cx, cy, r):
    f2 = P.V2.get(fr); xy = P.xy(fr, p); left = (xy[0] < 8) if xy else True
    nvec, rvec = (np.array([1, 0]), np.array([0, 1])) if left else (np.array([-1, 0]), np.array([0, -1]))
    d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(26, 32, 46), outline=LINE, width=2)
    d.line([(cx - r, cy - r - 12), (cx + r, cy - r - 12)], fill=WHITE, width=5)
    w = d.textlength('NET', font=f(13, True)); d.text((cx - w / 2, cy - r - 32), 'NET', font=f(13, True), fill=WHITE)
    rows = []
    for part, word, col, L in PART:
        g = P.bd.get((f2, p, part))
        if g is None: rows.append((word, col, None, '')); continue
        fv = np.array([g.fx.mean(), g.fy.mean()]); fv /= (np.linalg.norm(fv) or 1); up, rt = float(fv @ nvec), float(fv @ rvec)
        Lp = r * (0.95 if part == 'eyes' else 0.8 if part == 'shoulders' else 0.64 if part == 'knees' else 0.48)
        e = (cx + rt * Lp, cy - up * Lp); arrow(d, (cx, cy), e, col + (255,), 6 if part == 'shoulders' else 4)
        a = float(np.degrees(np.arctan2(rt, up)))
        rows.append((word, col, abs(a), 'right' if a > 10 else ('left' if a < -10 else 'straight')))
    d.ellipse([cx - 9, cy - 9, cx + 9, cy + 9], fill=COL[TEAM[p]], outline=INK, width=2)
    return rows


def duo_panel(d, P, fr, p, X, y):
    """two cards (eyes, knees), a top-down sketch that shows what the angle is measured from, and a plain legend"""
    e, k = dd.seg(P, p, fr, 'eyes'), dd.seg(P, p, fr, 'knees'); XR = W - 30; cw = (XR - X - 12) / 2
    for i, (lab, s, col) in enumerate((('EYES LOOK', e, WHITE), ('KNEES POINT', k, dd.GOLD))):
        x0 = X + i * (cw + 12); d.rounded_rectangle((x0, y, x0 + cw, y + 92), 14, fill=(21, 25, 37), outline=col + (150,), width=2)
        d.text((x0 + 16, y + 10), lab, font=f(14, True), fill=col)
        if s is None: d.text((x0 + 16, y + 40), 'not visible', font=f(18), fill=FAINT)
        else: d.text((x0 + 16, y + 26), f'{s["ang"]:.0f}°', font=f(40, True), fill=WHITE); d.text((x0 + 134, y + 36), 'from', font=f(13), fill=DIM); d.text((x0 + 134, y + 52), 'the net', font=f(13), fill=DIM); d.text((x0 + 16, y + 70), dd.word(s['ang']), font=f(13, True), fill=DIM)
    y += 108; xy = P.xy(fr, p); left = (xy[0] < 8) if xy else True
    nvec, rvec = (np.array([1, 0, 0]), np.array([0, 1, 0])) if left else (np.array([-1, 0, 0]), np.array([0, -1, 0]))
    cx, cy, R_ = X + 92, y + 118, 88
    d.line([(cx - 84, y + 8), (cx + 84, y + 8)], fill=WHITE, width=5); d.text((cx - 84, y + 14), 'NET', font=f(12, True), fill=WHITE)
    for j in range(0, 12, 2): d.line([(cx, cy - (cy - y - 10) * j / 12), (cx, cy - (cy - y - 10) * (j + 1) / 12)], fill=(200, 206, 220), width=2)
    d.text((cx + 6, y + 14), '0°', font=f(13, True), fill=(200, 206, 220))
    for s, col in ((e, WHITE), (k, dd.GOLD)):
        if s is None: continue
        up, rt = float(s['v'] @ nvec), float(s['v'] @ rvec)
        for j in range(24):
            r0, r1 = R_ * j / 24, R_ * (j + 1) / 24; d.line([(cx + rt * r0, cy - up * r0), (cx + rt * r1, cy - up * r1)], fill=col + (int(255 * (1 - j / 24) ** 1.1),), width=int(4 + 6 * j / 24))
        a1 = -90 + float(np.degrees(np.arctan2(rt, up))); rr = 34 if col == WHITE else 50
        d.arc([cx - rr, cy - rr, cx + rr, cy + rr], min(-90, a1), max(-90, a1), fill=col + (220,), width=3)
    d.ellipse([cx - 9, cy - 9, cx + 9, cy + 9], fill=COL[TEAM[p]], outline=INK, width=2)
    tx = X + 226
    d.text((tx, y + 2), 'WHAT THE LIGHTS MEASURE', font=f(12, True), fill=DIM)
    for i, (col, t1, t2) in enumerate(((WHITE, 'White light', 'where his eyes look'), (dd.GOLD, 'Gold light', 'where his knees point'), ((200, 206, 220), 'Number', 'how far it is turned from'))):
        yy = y + 26 + i * 40; d.rounded_rectangle((tx, yy + 3, tx + 6, yy + 33), 3, fill=col); d.text((tx + 14, yy), t1, font=f(15, True), fill=col); d.text((tx + 14, yy + 19), t2, font=f(13), fill=DIM)
    d.text((tx + 14, y + 26 + 2 * 40 + 35), 'straight at the net (0°)', font=f(13), fill=DIM)
    if e and k:
        gap = float(np.degrees(np.arccos(np.clip(e['v'] @ k['v'], -1, 1)))); yy = y + 178
        d.text((tx, yy), f'{gap:.0f}°', font=f(30, True), fill=WHITE); d.text((tx + 78, yy + 4), 'eyes vs knees', font=f(13), fill=DIM)
        d.text((tx, yy + 40), 'same direction' if gap < 25 else 'head turned from the legs' if gap < 70 else 'strong twist', font=f(13, True), fill=WHITE)


ZC = {}


def zoom_img(P, t, Z):
    key = (P.R, t.touch, Z)
    if key in ZC: return ZC[key]
    fr = int(t.frame); c = COL[TEAM[t.player]]; z = None
    if (fr, t.player) in P.box.index:
        b = P.box.loc[(fr, t.player)]; cx, cy = (b.x1 + b.x2) / 2, (b.y1 + b.y2) / 2; side = max(b.x2 - b.x1, b.y2 - b.y1) * 1.25 + 30
        src = Image.open(os.path.join(P.FD, f'{fr}.jpg')).convert('RGB').crop((int(cx - side / 2), int(cy - side / 2), int(cx + side / 2), int(cy + side / 2)))
        z = src.resize((Z * 2, Z * 2), Image.LANCZOS); dz = ImageDraw.Draw(z, 'RGBA'); sc = Z * 2 / side; sap = ps.sapiens()
        if (fr, t.player) in sap.index:
            s = sap.loc[(fr, t.player)]; ok = lambda j: s[f'{j}_s'] >= .35
            pt = lambda j: (np.array([s[f'{j}_x'], s[f'{j}_y']]) - [cx - side / 2, cy - side / 2]) * sc
            for sd in ('left', 'right'):
                if all(ok(f'{sd}_{j}') for j in ('hip', 'knee', 'ankle')):
                    A_, B_, C_ = pt(f'{sd}_hip'), pt(f'{sd}_knee'), pt(f'{sd}_ankle'); ang = ps.angle(A_, B_, C_)
                    dz.line([tuple(A_), tuple(B_), tuple(C_)], fill=(255, 255, 255, 235), width=5)
                    for q in (A_, B_, C_): dz.ellipse([q[0] - 7, q[1] - 7, q[0] + 7, q[1] + 7], fill=(255, 255, 255))
                    dz.text((B_[0] + (16 if sd == 'left' else -84), B_[1] - 16), f'{ang:.0f}°', font=f(30, True), fill=WHITE, stroke_width=4, stroke_fill=(0, 0, 0))
            if all(ok(j) for j in ('left_shoulder', 'right_shoulder', 'left_hip', 'right_hip')):
                sh = (pt('left_shoulder') + pt('right_shoulder')) / 2; hp = (pt('left_hip') + pt('right_hip')) / 2
                dz.line([tuple(hp), tuple(sh)], fill=c + (255,), width=6); dz.line([tuple(hp), (hp[0], sh[1])], fill=(255, 255, 255, 150), width=3)
        z = z.resize((Z, Z), Image.LANCZOS)
    ZC[key] = z; return z


def wrap(d, text, font, width):
    out, cur = [], ''
    for w_ in text.split():
        if d.textlength((cur + ' ' + w_).strip(), font=font) > width and cur: out.append(cur); cur = w_
        else: cur = (cur + ' ' + w_).strip()
    return out + [cur]


def touch_rows(P, t):
    fr = int(t.frame); tb = P.TB.loc[t.touch] if t.touch in P.TB.index else None; to = P.TO.loc[t.touch] if t.touch in P.TO.index else None
    sv = lambda v: v if isinstance(v, str) else None
    arr = (sv(tb.stance_label) or sv(tb.stance) or '–') if tb is not None else '–'
    arr = {'set': 'standing still', 'moving': 'on the move', 'jump': 'in the air', 'air': 'in the air', 'one_foot': 'on one foot'}.get(arr, arr)
    nx = P.nxt.get(fr); xy = P.xy(fr, t.player); sq = square_of(*xy)[0] if xy and square_of(*xy) else 'out'
    return [('BALL HEIGHT AT TOUCH', fmt(t.ball_height_m, ' m', 2)), ('BALL IN THE AIR AFTER', f'{(nx - fr) / 25:.2f} s' if nx else '–'),
            ('RESULT OF THE TOUCH', str(to.quality).replace('_', ' ') if to is not None else '–'), ('PLAYER ARRIVED', arr),
            ('KNEE BEND  L / R', f"{fmt(tb.knee_l, '°', 0)} / {fmt(tb.knee_r, '°', 0)}" if tb is not None else '–'),
            ('TRUNK LEAN', f"{fmt(tb.trunk_lean, '°', 0)} {sv(tb.trunk_lean_dir) or ''}" if tb is not None else '–'),
            ('DISTANCE TO THE NET', fmt(abs(8 - xy[0]) if xy else None, ' m')), ('SQUARE', sq)]


def frame(P, fr, st, touch=None):
    """touch = the touch the video is paused on (same layers stay on; only the pause badge and the highlight change)"""
    img = Image.new('RGB', (W, H), BG); img.paste(video(P, fr, st, touch), (0, 0))
    d = ImageDraw.Draw(img, 'RGBA'); f2 = P.V2.get(fr)
    d.rectangle([VW, 0, W, VH], fill=PANEL); X = VW + 28
    d.text((X, 16), f'POINT {P.R}', font=f(32, True), fill=WHITE)
    x = X + 200
    for txt, c_ in (('ISR', ISR), (f' {P.before[0]} – {P.before[1]} ', WHITE), ('BRA', BRA)):
        d.text((x, 22), txt, font=f(22, True), fill=c_); x += d.textlength(txt, font=f(22, True))
    d.line([(X, 64), (W - 28, 64)], fill=LINE, width=2); y = 84
    c = st['cov']; who = touch.player if touch is not None else st['arrows']
    y = court_panel(d, P, fr, st, X + 6, y) + 4
    d.line([(X, y), (W - 28, y)], fill=LINE, width=2); y += 14
    title = 'COVERAGE AT THE ATTACK' if c else (('AT THE TOUCH' if touch is not None else 'BEFORE THE TOUCH') if who else 'POSITIONS, COVERAGE, BODY DIRECTION')
    cols = [(X, 'PLAYER'), (X + 128, 'SQUARE'), (X + 206, 'EYES'), (X + 274, 'KNEES'), (X + 348, 'TO NET')]
    for cx_, lab in cols: d.text((cx_, y), lab, font=f(11, True), fill=DIM)
    y += 20
    for p in TEAM:
        xy = P.xy(fr, p); e, k = dd.seg(P, p, fr, 'eyes'), dd.seg(P, p, fr, 'knees'); on = (fr, p) in P.box.index
        if p == who: d.rounded_rectangle((X - 8, y - 3, W - 24, y + 29), 8, fill=(38, 46, 66), outline=(242, 244, 248, 255), width=2)
        d.ellipse([X, y + 6, X + 13, y + 19], fill=COL[TEAM[p]]); d.text((X + 21, y + 1), NAME[p], font=f(17, True), fill=WHITE)
        d.text((cols[1][0], y + 1), (square_of(*xy)[0] if xy and square_of(*xy) else 'out') if xy else '–', font=f(17, True), fill=WHITE)
        d.text((cols[2][0], y + 1), f"{e['ang']:.0f}°" if e and on else '–', font=f(17, True), fill=WHITE); d.text((cols[3][0], y + 1), f"{k['ang']:.0f}°" if k and on else '–', font=f(17, True), fill=WHITE)
        d.text((cols[4][0], y + 1), fmt(abs(8 - xy[0]) if xy else None, ' m'), font=f(17), fill=DIM); y += 34
    y += 4
    if c:
        cd = sm.cov_data(P, c); tin = cd['target_in'] if cd else None
        d.rounded_rectangle((X - 8, y, W - 24, y + 56), 10, fill=(21, 25, 37), outline=LINE, width=1)
        d.text((X + 4, y + 7), f"{NAME[c['attacker']]} attacks  ·  ball in the air {c['flight']:.2f} s  ·  reach {c['r']:.1f} m", font=f(14, True), fill=WHITE)
        d.text((X + 4, y + 30), 'the ball went to', font=f(14), fill=DIM); d.text((X + 122, y + 29), '–' if tin is None else 'covered space' if tin else 'OPEN space', font=f(15, True), fill=DIM if tin is None else GREEN if tin else RED)
        d.text((X + 270, y + 30), 'returned' if c['returned'] else 'point', font=f(14, True), fill=WHITE); y += 66
    else:
        for team in ('ISR', 'BRA'):
            if (f2, team) in P.form.index:
                r = P.form.loc[(f2, team)]; x0 = X + (0 if team == 'ISR' else 212)
                d.text((x0, y + 4), 'Israel' if team == 'ISR' else 'Brazil', font=f(14, True), fill=COL[team]); d.text((x0 + 56, y + 2), f'{r.distance:.1f} m apart', font=f(16, True), fill=WHITE)
        y += 36
    d.line([(X, y), (W - 28, y)], fill=LINE, width=2); y += 10
    d.text((X, y), 'HOW TO READ THE VIDEO', font=f(11, True), fill=DIM); y += 20
    for kind, t1, t2 in (('sq', 'Tinted square', 'the square the player stands in'), ('net', 'Dashed line', 'his distance to the net'),
                         ('eye', 'Beam from the head', 'where his eyes look'), ('knee', 'Two rings and an arrow', 'his knees, and where they point'),
                         ('disc', 'Circles on the map', 'the ground each player can reach')):
        if y + 30 > VH - 4: break
        ix, iy = X + 2, y + 15; lt = (242, 244, 248)
        if kind == 'sq': d.rectangle([ix, iy - 9, ix + 24, iy + 9], fill=ISR + (60,), outline=(242, 244, 248, 200), width=1)
        elif kind == 'net':
            for k in range(4): d.line([(ix + k * 7, iy), (ix + k * 7 + 4, iy)], fill=lt, width=2)
            d.line([(ix + 26, iy - 6), (ix + 26, iy + 6)], fill=lt, width=2)
        elif kind == 'disc': d.ellipse([ix, iy - 9, ix + 24, iy + 9], fill=ISR + (70,)); dotted(d, np.array([[ix + 12 + 12 * np.cos(a_), iy + 9 * np.sin(a_)] for a_ in np.linspace(0, 6.283, 20, endpoint=False)]), ISR + (255,), 5, 1.3)
        elif kind == 'grid':
            d.rectangle([ix, iy - 9, ix + 24, iy + 9], outline=lt, width=2); d.line([(ix + 8, iy - 9), (ix + 8, iy + 9)], fill=lt, width=1); d.line([(ix + 16, iy - 9), (ix + 16, iy + 9)], fill=lt, width=1)
        elif kind == 'eye':
            for j in range(12): d.line([(ix + 4 + j * 1.8, iy), (ix + 6 + j * 1.8, iy)], fill=lt + (int(255 * (1 - j / 12)),), width=5)
            d.ellipse([ix - 1, iy - 5, ix + 9, iy + 5], fill=PANEL, outline=lt, width=2)
        elif kind == 'knee':
            d.line([(ix + 4, iy - 8), (ix + 4, iy + 8)], fill=lt, width=2); d.line([(ix + 4, iy), (ix + 18, iy)], fill=lt, width=2); d.polygon([(ix + 25, iy), (ix + 17, iy - 5), (ix + 17, iy + 5)], fill=lt)
            for yy in (iy - 8, iy + 8): d.ellipse([ix, yy - 4, ix + 8, yy + 4], fill=PANEL, outline=lt, width=2)
        else: d.text((ix + 1, iy - 10), '75°', font=f(14, True), fill=lt)
        d.text((X + 38, y), t1, font=f(14, True), fill=WHITE); d.text((X + 38, y + 16), t2, font=f(12), fill=DIM); y += 33
    if touch is not None:                                   # pause badge on the video
        s_ = f"PAUSED AT THE TOUCH  ·  {NAME[touch.player]}  {touch.body_part} {touch.action}"; w = d.textlength(s_, font=f(20, True)) + 62
        d.rounded_rectangle((VW / 2 - w / 2, VH - 58, VW / 2 + w / 2, VH - 16), 21, fill=(6, 8, 13, 225), outline=COL[TEAM[touch.player]] + (255,), width=2)
        d.rectangle((VW / 2 - w / 2 + 20, VH - 47, VW / 2 - w / 2 + 26, VH - 27), fill=WHITE); d.rectangle((VW / 2 - w / 2 + 31, VH - 47, VW / 2 - w / 2 + 37, VH - 27), fill=WHITE)
        d.text((VW / 2 - w / 2 + 48, VH - 50), s_, font=f(20, True), fill=WHITE)
    # ---- strip under the video: what you see now  |  the last touch in numbers
    d.rectangle([0, VH, W, H], fill=BG); d.line([(0, VH), (W, VH)], fill=LINE, width=2)
    d.text((36, VH + 14), 'NOW ON SCREEN', font=f(12, True), fill=DIM); d.text((36, VH + 32), title, font=f(30, True), fill=WHITE)
    cap = st['caption'] if touch is None else 'The video is paused at the touch. Every layer stays on; the numbers of this touch are on the right.'
    for i, ln in enumerate(wrap(d, cap, f(17), 600)[:3]): d.text((36, VH + 76 + i * 24), ln, font=f(17), fill=DIM)
    d.text((36, VH + 168), 'TOUCHES IN THIS POINT', font=f(12, True), fill=DIM); x = 36; last = None
    for i, t in enumerate(P.T.itertuples()):
        done = t.frame <= fr; c_ = COL[TEAM[t.player]]
        if done: last = t
        d.ellipse([x, VH + 192, x + 40, VH + 232], fill=c_ if done else CARD, outline=c_, width=2)
        n = str(i + 1); w = d.textlength(n, font=f(17, True)); d.text((x + 20 - w / 2, VH + 201), n, font=f(17, True), fill=INK if done else c_); x += 50
    if last is not None and touch is not None or (last is not None and int(last.frame) == fr):
        i = [t.touch for t in P.T.itertuples()].index(last.touch); d.ellipse([36 + i * 50 - 4, VH + 188, 36 + i * 50 + 44, VH + 236], outline=WHITE, width=3)
    d.line([(672, VH + 16), (672, H - 16)], fill=LINE, width=2); X2 = 700
    if last is None:
        d.text((X2, VH + 14), 'LAST TOUCH', font=f(12, True), fill=DIM); d.text((X2, VH + 40), 'the first touch is coming', font=f(22), fill=FAINT)
    else:
        c_ = COL[TEAM[last.player]]; Z = 216; z = zoom_img(P, last, Z); live = touch is not None
        if z is not None:
            m = Image.new('L', (Z, Z), 0); ImageDraw.Draw(m).rounded_rectangle((0, 0, Z, Z), 14, fill=255); img.paste(z, (X2, VH + 34), m); d = ImageDraw.Draw(img, 'RGBA')
            d.rounded_rectangle((X2, VH + 34, X2 + Z, VH + 34 + Z), 14, outline=c_, width=4 if live else 2)
        d.text((X2, VH + 12), 'THE TOUCH NOW' if live else 'LAST TOUCH', font=f(12, True), fill=WHITE if live else DIM)
        X3 = X2 + Z + 28; n = [t.touch for t in P.T.itertuples()].index(last.touch) + 1
        hd = f"{n}  ·  {NAME[last.player].upper()}"; d.text((X3, VH + 26), hd, font=f(28, True), fill=c_)
        d.text((X3 + d.textlength(hd + '   ', font=f(28, True)), VH + 33), f"{last.body_part}{' ' + last.limb_side if isinstance(last.limb_side, str) else ''}  ·  {last.action}", font=f(21, True), fill=WHITE)
        cw = (W - 30 - X3) / 4
        for i, (lab, val) in enumerate(touch_rows(P, last)):
            cx_, cy_ = X3 + (i % 4) * cw, VH + 78 + (i // 4) * 88
            d.rounded_rectangle((cx_, cy_, cx_ + cw - 12, cy_ + 76), 12, fill=(21, 25, 37), outline=LINE, width=1)
            d.text((cx_ + 14, cy_ + 10), lab, font=f(11, True), fill=DIM); d.text((cx_ + 14, cy_ + 32), str(val), font=f(25, True), fill=WHITE)
    return img


def build(out, rallies):
    pts = [ps.Point(R) for R in rallies]
    ff = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', '25', '-i', '-',
                           '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '19', '-preset', 'medium', '-movflags', '+faststart', out], stdin=subprocess.PIPE)
    put = lambda im, n: [ff.stdin.write(im.tobytes()) for _ in range(n)]
    def fade(a, b, n=10):
        for i in range(n): put(Image.blend(a, b, (i + 1) / n), 1)
    first = os.path.join(pts[0].FD, f'{pts[0].A}.jpg')
    prev = ps.title_card([('ISRAEL  vs  BRAZIL', 72, WHITE), ('EFVL World Challenge Graz 2022  ·  final', 30, ps.GOLD)],
                         [f"Points {' and '.join(str(p.R) for p in pts)}", 'the 9 squares, the coverage and the body direction of every player, all the time'], first)
    put(prev, 100)
    for P in pts:
        pln = sm.plan(P)
        for fr_, st_ in pln.items():      # body direction is shown a little longer than before
            pass
        t0 = ps.title_card([(f'POINT {P.R}', 96, WHITE), (f'ISR {P.before[0]} – {P.before[1]} BRA  ·  {len(P.T)} touches', 32, ps.GOLD)], ['half speed  ·  the video pauses at every touch and all the data stays on screen'], os.path.join(P.FD, f'{P.A}.jpg'))
        fade(prev, t0); put(t0, 60)
        im = frame(P, P.A, pln[P.A]); fade(t0, im)
        tf = {int(t.frame): t for t in P.T.itertuples()}
        for fr in range(P.A, P.B + 1):
            im = frame(P, fr, pln[fr]); put(im, 3 if (pln[fr]['arrows'] and not pln[fr]['cov']) else 2)
            if fr in tf:
                fz = frame(P, fr, dict(pln.get(fr - 1, pln[fr]), arrows=tf[fr].player), touch=tf[fr]); fade(im, fz, 6); put(fz, 70); fade(fz, im, 6)
            if fr == (P.LAND_F or P.B): put(im, 30)
            if fr % 50 == 0: print(P.R, fr, flush=True)
        end = ps.title_card([(f"POINT {'ISRAEL' if P.WIN == 'ISR' else 'BRAZIL'}", 84, ISR if P.WIN == 'ISR' else BRA),
                             (f"{NAME[P.LAST.player]}'s {P.LAST.body_part} {P.LAST.action}" + (f"  ·  lands in {P.pe.square}" if isinstance(P.pe.square, str) else ''), 34, WHITE),
                             (f'ISR {P.after[0]} – {P.after[1]} BRA', 40, ps.GOLD)], [], os.path.join(P.FD, f'{P.B}.jpg'))
        fade(im, end); put(end, 85); prev = end
    ff.stdin.close(); ff.wait(); print('wrote', out)


if __name__ == '__main__':
    sm.LEAD = 18
    if '--preview' in sys.argv:
        k = sys.argv.index('--preview'); R, fr = int(sys.argv[k + 1]), int(sys.argv[k + 2]); P = ps.Point(R); pln = sm.plan(P)
        t = [x for x in P.T.itertuples() if int(x.frame) == fr][0] if len(sys.argv) > k + 3 else None
        frame(P, fr, dict(pln.get(fr - 1, pln[fr]), arrows=t.player) if t else pln[fr], touch=t).save(os.path.join(S, f'design1_{R}_{fr}{"_t" if t else ""}.jpg'), quality=88)
    else:
        build(sys.argv[1], [int(x) for x in sys.argv[2:]])
