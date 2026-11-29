"""Presentation video, one layer at a time: the point, coverage, distances, body direction, body at each touch.
usage: python point_layers.py OUT.mp4 R1 R2 ... | --preview R CHAPTER FRAME"""
import os, sys, subprocess
import numpy as np, pandas as pd
from PIL import Image, ImageDraw, ImageFilter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import point_show as ps
from point_show import f, P2, pill, arrow, angle, clip_disc, TEAM, NAME, COL, ISR, BRA, RED, GREEN, K

S = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'cache')
W, H = 1920, 1080
VW, VH = 1440, 810                      # video area (top-left); panel on the right; strip at the bottom
BG, PANEL, CARD, LINE = (13, 16, 23), (20, 25, 35), (30, 37, 51), (52, 61, 80)
WHITE, DIM, FAINT, INK = (240, 243, 248), (150, 160, 180), (95, 104, 124), (14, 18, 26)
CH = [('THE POINT', 'The rally as it was played: who touched the ball, with what, and what happened.'),
      ('COURT COVERAGE', 'Coloured zone = what each player can reach in 0.8 s, inside his own half. Red = nobody reaches it.'),
      ('DISTANCES', 'Line between partners = how far apart they are. Dashed line = each player\'s distance to the net.'),
      ('BODY DIRECTION', 'An arrow from each body part shows where it points:  E eyes · S shoulders · K knees · F feet.'),
      ('THE BODY AT EACH TOUCH', 'Freeze on every touch: knee angles, trunk lean, feet, and the ball.')]
PARTS = [('eyes', 'E', 1.5), ('shoulders', 'S', 1.25), ('knees', 'K', 1.0), ('feet', 'F', 0.85)]


def tags(d, P, fr, small=False):
    for p in TEAM:
        if (fr, p) in P.box.index:
            b = P.box.loc[(fr, p)]
            pill(d, (b.x1 + b.x2) / 2 * K, b.y1 * K - 44 * K, NAME[p], f(20 * K, True), INK, COL[TEAM[p]] + (240,), anchor='mt')


def ball(d, P, fr, label=True):
    pts = [P.bpx.loc[g, ['center_x', 'center_y']].values * K for g in range(fr - 14, fr + 1) if g in P.bpx.index]
    for k in range(1, len(pts)): d.line([tuple(pts[k - 1]), tuple(pts[k])], fill=(255, 255, 255, 40 + 14 * k), width=int((2 + k * .3) * K))
    if fr in P.bpx.index:
        bx, by = P.bpx.loc[fr, ['center_x', 'center_y']].values * K
        d.ellipse([bx - 22 * K, by - 22 * K, bx + 22 * K, by + 22 * K], outline=(255, 255, 255, 255), width=3 * K)
        f2 = P.V2.get(fr)
        if label and f2 in P.bh.index and np.isfinite(P.bh.at[f2, 'height_m']):
            q = P.bh.loc[f2]; gp = P2([[q.court_x_m, q.court_y_m, 0]])[0]
            d.line([(bx, by + 22 * K), tuple(gp)], fill=(255, 255, 255, 120), width=2 * K)
            d.ellipse([gp[0] - 10 * K, gp[1] - 5 * K, gp[0] + 10 * K, gp[1] + 5 * K], fill=(0, 0, 0, 120))
            pill(d, bx + 28 * K, by - 26 * K, f'{q.height_m:.1f} m', f(17 * K, True), INK, (255, 255, 255, 230), pad=5)


def coverage(P, fr):
    out = {}
    for half, (x0, x1) in enumerate(((0, 8), (8, 16))):
        pl = [p for p in TEAM if P.xy(fr, p) and ((P.xy(fr, p)[0] < 8) == (half == 0))]
        if not pl: continue
        cells = P.cells[(P.cells[:, 0] >= x0) & (P.cells[:, 0] < x1)]
        dist = np.min(np.stack([np.hypot(cells[:, 0] - P.xy(fr, p)[0], cells[:, 1] - P.xy(fr, p)[1]) for p in pl]), 0)
        out[half] = dict(team=TEAM[pl[0]], players=pl, unc=cells[dist > P.reach], pct=100 * (dist > P.reach).mean(), x0=x0, x1=x1)
    return out


def video(P, fr, ch, spot=None):
    base = Image.open(os.path.join(P.FD, f'{fr}.jpg')).convert('RGBA')
    ov = Image.new('RGBA', (1920 * K, 1080 * K)); d = ImageDraw.Draw(ov, 'RGBA'); f2 = P.V2.get(fr)
    xy = {p: P.xy(fr, p) for p in TEAM}
    if ch == 1:
        for h_, c in coverage(P, fr).items():
            for cx, cy in c['unc']:
                q = P2([[cx - .125, cy - .125, 0], [cx + .125, cy - .125, 0], [cx + .125, cy + .125, 0], [cx - .125, cy + .125, 0]])
                d.polygon([tuple(v) for v in q], fill=(235, 45, 55, 78))
            for p in c['players']:
                poly = clip_disc(*xy[p], P.reach, c['x0'], c['x1']); q = P2(np.c_[poly, np.zeros(len(poly))])
                d.polygon([tuple(v) for v in q], fill=COL[c['team']] + (55,), outline=COL[c['team']] + (255,), width=2 * K)
    if ch == 2:
        for team in ('ISR', 'BRA'):
            ps_ = [p for p in TEAM if TEAM[p] == team and xy[p]]
            if len(ps_) == 2:
                q = P2([[*xy[ps_[0]], 0], [*xy[ps_[1]], 0]]); d.line([tuple(q[0]), tuple(q[1])], fill=COL[team] + (255,), width=5 * K)
                for e in q: d.ellipse([e[0] - 9 * K, e[1] - 5 * K, e[0] + 9 * K, e[1] + 5 * K], fill=COL[team] + (255,))
                m = (q[0] + q[1]) / 2; dist = np.hypot(xy[ps_[0]][0] - xy[ps_[1]][0], xy[ps_[0]][1] - xy[ps_[1]][1])
                pill(d, m[0], m[1] - 16 * K, f'{dist:.1f} m', f(22 * K, True), INK, COL[team] + (255,), anchor='mt')
        for p in TEAM:
            if xy[p]:
                x, y = xy[p]; q = P2([[x, y, 0], [8, y, 0]])
                for k in range(14):
                    a = q[0] + (q[1] - q[0]) * k / 14; b = q[0] + (q[1] - q[0]) * (k + .55) / 14; d.line([tuple(a), tuple(b)], fill=(255, 255, 255, 230), width=3 * K)
                m = q[0] + (q[1] - q[0]) * .5
                pill(d, m[0], m[1] + 8 * K, f'{abs(8 - x):.1f} m', f(17 * K, True), INK, (255, 255, 255, 235), pad=5, anchor='mt')
    if ch == 3:
        for p in TEAM:
            for part, letter, L in PARTS:
                g = P.bd.get((f2, p, part))
                if g is None: continue
                o = np.array([g.ox.mean(), g.oy.mean(), g.oz.mean()]); fv = np.array([g.fx.mean(), g.fy.mean(), 0]); fv /= (np.linalg.norm(fv) or 1)
                q = P2([o, o + fv * L]); arrow(d, q[0], q[1], (255, 255, 255, 245), 4 * K)
                t = q[1] + (q[1] - q[0]) / (np.linalg.norm(q[1] - q[0]) + 1e-6) * 16 * K
                d.ellipse([t[0] - 13 * K, t[1] - 13 * K, t[0] + 13 * K, t[1] + 13 * K], fill=COL[TEAM[p]] + (255,), outline=(0, 0, 0, 160), width=K)
                w = d.textlength(letter, font=f(16 * K, True)); d.text((t[0] - w / 2, t[1] - 10 * K), letter, font=f(16 * K, True), fill=INK)
    tags(d, P, fr); ball(d, P, fr, label=ch in (0, 4))
    if ch == 0:
        for t in P.T[(P.T.frame - fr).abs() <= 9].itertuples():
            if (fr, t.player) in P.box.index:
                b = P.box.loc[(fr, t.player)]
                txt = f"{t.body_part}{' ' + t.limb_side if isinstance(t.limb_side, str) else ''}  ·  {t.action}"
                pill(d, (b.x1 + b.x2) / 2 * K, b.y2 * K + 10 * K, txt, f(24 * K, True), INK, COL[TEAM[t.player]] + (245,), pad=9, anchor='mt')
        if P.LAND and P.LAND_F and fr >= P.LAND_F:
            L = P2([[*P.LAND, 0]])[0]
            for s_ in (1, -1): d.line([(L[0] - 26 * K, L[1] - 13 * K * s_), (L[0] + 26 * K, L[1] + 13 * K * s_)], fill=RED + (255,), width=7 * K)
    if spot is not None:      # spotlight on one player: darken the rest
        b = P.box.loc[(fr, spot)] if (fr, spot) in P.box.index else None
        if b is not None:
            dark = Image.new('RGBA', base.size, (0, 0, 0, 150)); m = Image.new('L', base.size, 255)
            pad = 70; ImageDraw.Draw(m).ellipse([b.x1 - pad, b.y1 - pad, b.x2 + pad, b.y2 + pad], fill=0)
            dark.putalpha(Image.composite(Image.new('L', base.size, 150), Image.new('L', base.size, 0), m.filter(ImageFilter.GaussianBlur(30))))
            base.alpha_composite(dark)
    base.alpha_composite(ov.resize((1920, 1080), Image.LANCZOS))
    return base.convert('RGB').resize((VW, VH), Image.LANCZOS)


def table(d, x, y, heads, rows, widths, rh=46, hf=13, vf=19):
    cx = x
    for h_, w in zip(heads, widths):
        d.text((cx, y), h_, font=f(hf, True), fill=DIM); cx += w
    y += 26
    for name, col, vals in rows:
        d.rounded_rectangle((x - 12, y - 6, x + sum(widths) - 4, y + rh - 12), 8, fill=CARD)
        d.ellipse([x, y + 6, x + 14, y + 20], fill=col); d.text((x + 22, y), name, font=f(vf, True), fill=WHITE)
        cx = x + widths[0]
        for v, w in zip(vals, widths[1:]):
            d.text((cx, y), str(v), font=f(vf, True), fill=WHITE); cx += w
        y += rh
    return y


def minicourt(d, P, fr, x, y, w, cov=None):
    h = w / 2
    d.rounded_rectangle((x - 10, y - 10, x + w + 10, y + h + 10), 8, fill=(190, 156, 108))
    c = lambda X, Y: (x + X / 16 * w, y + Y / 8 * h)
    if cov:
        for h_, cc in cov.items():
            for cx, cy in cc['unc']:
                a = c(cx - .125, cy - .125); b = c(cx + .125, cy + .125); d.rectangle([*a, *b], fill=(225, 50, 55, 150))
            for p in cc['players']:
                poly = clip_disc(*P.xy(fr, p), P.reach, cc['x0'], cc['x1']); d.polygon([c(*v) for v in poly], outline=COL[cc['team']], fill=COL[cc['team']] + (70,))
    d.rectangle((x, y, x + w, y + h), outline=(255, 255, 255), width=2); d.line([(x + w / 2, y - 6), (x + w / 2, y + h + 6)], fill=(255, 255, 255), width=4)
    for p in TEAM:
        if P.xy(fr, p):
            X, Y = c(*np.clip(P.xy(fr, p), [-.5, -.5], [16.5, 8.5])); d.ellipse([X - 11, Y - 11, X + 11, Y + 11], fill=COL[TEAM[p]], outline=INK, width=2)
            d.text((X - 5, Y - 9), NAME[p][0], font=f(15, True), fill=INK)


def fmt(v, u='', nd=1):
    try:
        v = float(v); return f'{v:.{nd}f}{u}' if np.isfinite(v) else '–'
    except (TypeError, ValueError):
        return '–'


def frame(P, fr, ch, touch=None):
    img = Image.new('RGB', (W, H), BG)
    img.paste(video(P, fr, ch, spot=touch.player if touch is not None else None), (0, 0))
    d = ImageDraw.Draw(img, 'RGBA'); f2 = P.V2.get(fr)
    # ---- panel header
    d.rectangle([VW, 0, W, VH], fill=PANEL); X = VW + 28
    d.text((X, 22), f'POINT {P.R}', font=f(38, True), fill=WHITE)
    x = X
    for txt, c in (('ISR', ISR), (f' {P.before[0]} – {P.before[1]} ', WHITE), ('BRA', BRA)):
        d.text((x, 74), txt, font=f(24, True), fill=c); x += d.textlength(txt, font=f(24, True))
    if ch == 0 and fr >= P.END: d.text((x + 10, 74), f'→ {P.after[0]} – {P.after[1]}', font=f(24, True), fill=GREEN)
    d.line([(X, 118), (W - 28, 118)], fill=LINE, width=2)
    y = 138
    if ch == 0:
        d.text((X, y), 'TOUCHES', font=f(13, True), fill=DIM); y += 26
        for i, t in enumerate(P.T.itertuples()):
            done = t.frame <= fr; c = COL[TEAM[t.player]]
            if abs(t.frame - fr) <= 9: d.rounded_rectangle((X - 12, y - 5, W - 20, y + 47), 8, fill=c + (60,))
            col = WHITE if done else FAINT
            d.ellipse([X, y + 6, X + 14, y + 20], fill=c if done else FAINT); d.text((X + 24, y), NAME[t.player], font=f(19, True), fill=col)
            d.text((X + 150, y), f"{t.body_part}{' ' + t.limb_side[0].upper() if isinstance(t.limb_side, str) else ''}", font=f(17), fill=col)
            d.text((X + 260, y), t.action, font=f(17, True), fill=col)
            if done and t.touch in P.TO.index: d.text((X + 24, y + 24), str(P.TO.loc[t.touch].quality).replace('_', ' ') + f"  ·  ball {fmt(t.ball_height_m, ' m')}", font=f(13), fill=DIM)
            y += 58
    elif ch == 1:
        cov = coverage(P, fr); minicourt(d, P, fr, X + 6, y + 8, 410, cov); y += 250
        d.text((X, y), 'OUT OF REACH RIGHT NOW', font=f(13, True), fill=DIM); y += 30
        for h_, c in sorted(cov.items(), key=lambda kv: kv[1]['team'] != 'ISR'):
            col = COL[c['team']]
            d.text((X, y), 'Israel' if c['team'] == 'ISR' else 'Brazil', font=f(22, True), fill=col)
            d.text((X + 300, y - 12), f"{c['pct']:.0f}%", font=f(46, True), fill=WHITE)
            d.rounded_rectangle((X, y + 44, X + 420, y + 60), 8, fill=CARD); d.rounded_rectangle((X, y + 44, X + max(8, 4.2 * c['pct']), y + 60), 8, fill=RED)
            d.text((X, y + 68), 'of its half is beyond both players', font=f(14), fill=DIM); y += 118
        d.text((X, VH - 60), f'reach = {P.reach:.1f} m in 0.8 s  (speed and reaction', font=f(13), fill=FAINT)
        d.text((X, VH - 40), 'measured on the balls that were returned)', font=f(13), fill=FAINT)
    elif ch == 2:
        rows = []
        for p in TEAM:
            xy = P.xy(fr, p); q = P.pos.loc[(fr, p)] if (fr, p) in P.pos.index else None
            part = fmt(P.form.loc[(f2, TEAM[p])].distance, ' m') if (f2, TEAM[p]) in P.form.index else '–'
            rows.append((NAME[p], COL[TEAM[p]], [fmt(abs(8 - xy[0]) if xy else None, ' m'), part, fmt(q.speed if q is not None else None), fmt(q.run if q is not None else None, ' m')]))
        y = table(d, X, y, ['PLAYER', 'TO NET', 'PARTNER', 'SPEED', 'RUN'], rows, [136, 78, 88, 84, 60], rh=54)
        y += 16; d.text((X, y), 'PAIR SHAPE', font=f(13, True), fill=DIM); y += 28
        for team in ('ISR', 'BRA'):
            if (f2, team) in P.form.index:
                r = P.form.loc[(f2, team)]
                d.text((X, y), 'Israel' if team == 'ISR' else 'Brazil', font=f(20, True), fill=COL[team])
                d.text((X + 110, y), str(r.formation).replace('_', ' '), font=f(20, True), fill=WHITE)
                d.text((X, y + 28), f'front–back {r.depth_gap:.1f} m  ·  side–side {r.lateral_gap:.1f} m', font=f(15), fill=DIM); y += 70
    elif ch == 3:
        rows = []
        for p in TEAM:
            vals = []
            for part, _, _ in PARTS:
                g = P.bd.get((f2, p, part)); vals.append(f"{abs(g.angle_to_net_deg.mean()):.0f}°" if g is not None else '–')
            rows.append((NAME[p], COL[TEAM[p]], vals))
        y = table(d, X, y, ['PLAYER', 'E eyes', 'S shldr', 'K knees', 'F feet'], rows, [136, 74, 88, 78, 60], rh=54)
        y += 18; d.text((X, y), 'HOW TO READ THE ANGLE', font=f(13, True), fill=DIM); y += 30
        for a, t_ in (('0°', 'pointing straight at the net'), ('90°', 'side-on to the net'), ('180°', 'back to the net')):
            d.text((X, y), a, font=f(22, True), fill=WHITE); d.text((X + 80, y + 3), t_, font=f(17), fill=DIM); y += 38
        y += 10; d.text((X, y), 'SHOULDERS NOW', font=f(13, True), fill=DIM); y += 28
        for p in TEAM:
            g = P.bd.get((f2, p, 'shoulders'))
            if g is None: continue
            a = abs(g.angle_to_net_deg.mean()); w_ = 'facing the net' if a < 30 else ('half turned' if a < 60 else ('side-on' if a < 120 else 'back to the net'))
            d.text((X, y), NAME[p], font=f(17, True), fill=COL[TEAM[p]]); d.text((X + 110, y), w_, font=f(17), fill=WHITE); y += 28
    elif ch == 4 and touch is not None:
        y = touch_panel(img, d, P, touch, X, y)
    # ---- bottom strip
    d.rectangle([0, VH, W, H], fill=BG); d.line([(0, VH), (W, VH)], fill=LINE, width=2)
    for i in range(5):
        on = i == ch; x0 = 36 + i * 46
        d.ellipse([x0, VH + 30, x0 + 30, VH + 60], fill=WHITE if on else CARD, outline=LINE, width=2)
        w = d.textlength(str(i + 1), font=f(16, True)); d.text((x0 + 15 - w / 2, VH + 35), str(i + 1), font=f(16, True), fill=INK if on else DIM)
    d.text((290, VH + 22), CH[ch][0], font=f(36, True), fill=WHITE)
    d.text((36, VH + 82), CH[ch][1], font=f(21), fill=DIM)
    x = 36; yy = VH + 150
    for t in P.T.itertuples():
        done = t.frame <= fr; now = (touch is not None and t.touch == touch.touch) or (touch is None and abs(t.frame - fr) <= 9); c = COL[TEAM[t.player]]
        s_ = f"{NAME[t.player]}  {t.body_part} {t.action}"; w = d.textlength(s_, font=f(15, True)) + 24
        if x + w > W - 30: x = 36; yy += 52
        d.rounded_rectangle((x, yy, x + w, yy + 42), 10, fill=c if (done or now) else CARD, outline=WHITE if now else None, width=3)
        d.text((x + 12, yy + 11), s_, font=f(15, True), fill=INK if (done or now) else FAINT); x += w + 10
    return img


def touch_panel(img, d, P, t, X, y):
    fr = int(t.frame); c = COL[TEAM[t.player]]
    d.rounded_rectangle((X - 12, y - 6, W - 20, y + 64), 10, fill=c)
    d.text((X + 4, y - 2), NAME[t.player].upper(), font=f(30, True), fill=INK)
    d.text((X + 4, y + 34), f"{t.body_part}{' ' + t.limb_side if isinstance(t.limb_side, str) else ''}  ·  {t.action}", font=f(18, True), fill=INK); y += 80
    # zoomed crop of the player with knee arcs and trunk lean
    if (fr, t.player) in P.box.index:
        b = P.box.loc[(fr, t.player)]; cx, cy = (b.x1 + b.x2) / 2, (b.y1 + b.y2) / 2; side = max(b.x2 - b.x1, b.y2 - b.y1) * 1.25 + 30
        src = Image.open(os.path.join(P.FD, f'{fr}.jpg')).convert('RGB').crop((int(cx - side / 2), int(cy - side / 2), int(cx + side / 2), int(cy + side / 2)))
        Z = 228; z = src.resize((Z * 2, Z * 2), Image.LANCZOS); dz = ImageDraw.Draw(z, 'RGBA'); sc = Z * 2 / side
        sap = ps.sapiens()
        if (fr, t.player) in sap.index:
            s = sap.loc[(fr, t.player)]; ok = lambda j: s[f'{j}_s'] >= .35
            pt = lambda j: (np.array([s[f'{j}_x'], s[f'{j}_y']]) - [cx - side / 2, cy - side / 2]) * sc
            for sd in ('left', 'right'):
                if all(ok(f'{sd}_{j}') for j in ('hip', 'knee', 'ankle')):
                    A_, B_, C_ = pt(f'{sd}_hip'), pt(f'{sd}_knee'), pt(f'{sd}_ankle'); ang = angle(A_, B_, C_)
                    dz.line([tuple(A_), tuple(B_), tuple(C_)], fill=(255, 255, 255, 235), width=5)
                    for e in (A_, B_, C_): dz.ellipse([e[0] - 7, e[1] - 7, e[0] + 7, e[1] + 7], fill=(255, 255, 255))
                    dz.text((B_[0] + (16 if sd == 'left' else -84), B_[1] - 16), f'{ang:.0f}°', font=f(30, True), fill=WHITE, stroke_width=4, stroke_fill=(0, 0, 0))
            if all(ok(j) for j in ('left_shoulder', 'right_shoulder', 'left_hip', 'right_hip')):
                sh = (pt('left_shoulder') + pt('right_shoulder')) / 2; hp = (pt('left_hip') + pt('right_hip')) / 2
                dz.line([tuple(hp), tuple(sh)], fill=c + (255,), width=6); dz.line([tuple(hp), (hp[0], sh[1])], fill=(255, 255, 255, 150), width=3)
        z = z.resize((Z, Z), Image.LANCZOS); m = Image.new('L', (Z, Z), 0); ImageDraw.Draw(m).rounded_rectangle((0, 0, Z, Z), 14, fill=255)
        img.paste(z, (X + 96, y), m); d = ImageDraw.Draw(img, 'RGBA'); d.rounded_rectangle((X + 96, y, X + 96 + Z, y + Z), 14, outline=c, width=3)
        d.text((X + 60, y + Z + 6), 'white = legs with knee angle · colour = trunk', font=f(12), fill=FAINT); y += Z + 34
    tb = P.TB.loc[t.touch] if t.touch in P.TB.index else None; ts = P.TS.loc[t.touch] if t.touch in P.TS.index else None; to = P.TO.loc[t.touch] if t.touch in P.TO.index else None
    sv = lambda v: v if isinstance(v, str) else None
    arr = (sv(tb.stance_label) or sv(tb.stance) or '–') if tb is not None else '–'
    arr = {'set': 'standing still', 'moving': 'on the move', 'jump': 'in the air', 'air': 'in the air', 'one_foot': 'on one foot'}.get(arr, arr)
    nx = P.nxt.get(fr); xy = P.xy(fr, t.player)
    groups = [('BODY', [('knees L / R', f"{fmt(tb.knee_l, '°', 0)} / {fmt(tb.knee_r, '°', 0)}" if tb is not None else '–'),
                        ('trunk lean', f"{fmt(tb.trunk_lean, '°', 0)} {sv(tb.trunk_lean_dir) or ''}" if tb is not None else '–'),
                        ('arrived', arr)] + ([('feet apart', fmt(P.CS.loc[t.touch].stance, ' m', 2))] if t.body_part == 'chest' and t.touch in P.CS.index else [])),
              ('BALL', [('height at touch', fmt(t.ball_height_m, ' m', 2)), ('in the air to next touch', f'{(nx - fr) / 25:.2f} s' if nx else '–')]),
              ('RESULT', [('after this touch', str(to.quality).replace('_', ' ') if to is not None else '–'), ('to the net', fmt(abs(8 - xy[0]) if xy else None, ' m'))])]
    for gname, rows in groups:
        d.text((X, y), gname, font=f(12, True), fill=DIM); y += 20
        for lab, val in rows:
            d.text((X, y), lab, font=f(16), fill=DIM); vw = d.textlength(str(val), font=f(19, True)); d.text((W - 30 - vw, y - 2), str(val), font=f(19, True), fill=WHITE); y += 29
        y += 6
    return y


def build(out, rallies):
    pts = [ps.Point(R) for R in rallies]
    ff = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', '25', '-i', '-',
                           '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '18', '-preset', 'medium', '-movflags', '+faststart', out], stdin=subprocess.PIPE)
    put = lambda im, n: [ff.stdin.write(im.tobytes()) for _ in range(n)]
    def fade(a, b, n=10):
        for i in range(n): put(Image.blend(a, b, (i + 1) / n), 1)
    first = os.path.join(pts[0].FD, f'{pts[0].A}.jpg')
    prev = ps.title_card([('ISRAEL  vs  BRAZIL', 72, WHITE), ('EFVL World Challenge Graz 2022  ·  final', 30, ps.GOLD)],
                         [f"Points {' and '.join(str(p.R) for p in pts)}  ·  one layer of information at a time"], first)
    put(prev, 90)
    for P in pts:
        t0 = ps.title_card([(f'POINT {P.R}', 96, WHITE), (f'ISR {P.before[0]} – {P.before[1]} BRA  ·  {len(P.T)} touches', 32, ps.GOLD)], [], os.path.join(P.FD, f'{P.A}.jpg'))
        fade(prev, t0); put(t0, 55); prev = t0
        for ch in range(4):
            tc = ps.title_card([(f'{ch + 1}  ·  {CH[ch][0]}', 64, WHITE)], [CH[ch][1]], os.path.join(P.FD, f'{P.A}.jpg'))
            fade(prev, tc); put(tc, 60)
            first_f = frame(P, P.A, ch); fade(tc, first_f)
            for fr in range(P.A, P.B + 1):
                im = frame(P, fr, ch); put(im, 1 if ch == 0 else 2)
                if ch == 0 and fr == P.END: put(im, 30)
            prev = im; print(P.R, 'chapter', ch + 1, flush=True)
        tc = ps.title_card([(f'5  ·  {CH[4][0]}', 64, WHITE)], [CH[4][1]], os.path.join(P.FD, f'{P.A}.jpg'))
        fade(prev, tc); put(tc, 60); prev = tc
        for t in P.T.itertuples():
            im = frame(P, int(t.frame), 4, touch=t); fade(prev, im, 8); put(im, 80); prev = im
        end = ps.title_card([(f"POINT {'ISRAEL' if P.WIN == 'ISR' else 'BRAZIL'}", 84, ISR if P.WIN == 'ISR' else BRA),
                             (f"{NAME[P.LAST.player]}'s {P.LAST.body_part} {P.LAST.action}" + (f"  ·  lands in {P.pe.square}" if isinstance(P.pe.square, str) else ''), 34, WHITE),
                             (f'ISR {P.after[0]} – {P.after[1]} BRA', 40, ps.GOLD)], [], os.path.join(P.FD, f'{P.B}.jpg'))
        fade(prev, end); put(end, 80); prev = end
    ff.stdin.close(); ff.wait(); print('wrote', out)


if __name__ == '__main__':
    if '--preview' in sys.argv:
        k = sys.argv.index('--preview'); R, ch, fr = int(sys.argv[k + 1]), int(sys.argv[k + 2]), int(sys.argv[k + 3]); P = ps.Point(R)
        t = None
        if ch == 4: t = [x for x in P.T.itertuples() if int(x.frame) == fr][0]
        frame(P, fr, ch, touch=t).save(os.path.join(S, f'ly_{R}_{ch}_{fr}.jpg'), quality=88)
    else:
        build(sys.argv[1], [int(x) for x in sys.argv[2:]])
