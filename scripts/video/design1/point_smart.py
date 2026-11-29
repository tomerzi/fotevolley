"""One continuous pass per point; each layer appears when it matters.
 - before a touch: body direction of the player about to touch
 - at the touch: freeze, spotlight, zoom with knee angles, data
 - own ball (reception / set): distance between the partners with the ball
 - from an attack until the ball arrives: the defenders' realistic reach and where the ball goes
usage: python point_smart.py OUT.mp4 R1 R2 ... | --preview R FRAME [freeze]"""
import os, sys, subprocess
import numpy as np, pandas as pd
from PIL import Image, ImageDraw, ImageFilter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import point_show as ps, point_layers as pl
from point_show import f, P2, pill, arrow, clip_disc, TEAM, NAME, COL, ISR, BRA, RED, GREEN, K
from point_layers import W, H, VW, VH, BG, PANEL, CARD, LINE, WHITE, DIM, FAINT, INK, PARTS, fmt

S = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'cache')
MOVE_SPEED = 1.8      # m/s: median speed of defenders who returned an attack (82 returned attacks in this match)
LEAD = 14             # frames before a touch: show the toucher's body direction


def plan(P):
    """What to show in every frame."""
    T = list(P.T.itertuples()); out = {}
    inv = {v: k for k, v in P.V2.items()}
    for fr in range(P.A, P.B + 1):
        prev = [t for t in T if t.frame <= fr]; nxt = [t for t in T if t.frame > fr]
        tp = prev[-1] if prev else None; tn = nxt[0] if nxt else None
        st = dict(arrows=None, cov=None, pair=None, caption='')
        if tn is not None and tn.frame - fr <= LEAD:
            st['arrows'] = tn.player; st['caption'] = f"{NAME[tn.player]} is about to touch the ball: white light shows where his eyes look, gold light where his knees point. The number is how far each is turned from straight at the net"
        if tp is not None and tp.action == 'attack':
            end = tn.frame if tn is not None else (P.LAND_F or tp.frame + 25)
            if fr <= end:
                flight = (end - tp.frame) / 25; r = float(np.clip(MOVE_SPEED * flight, 0.8, 2.6))
                defn = 'BRA' if tp.team == 'ISR' else 'ISR'
                if tn is not None:
                    target = P.xy(int(tn.frame), tn.player)       # where the defender actually met the ball
                else:
                    target = P.LAND
                st['cov'] = dict(team=defn, at=int(tp.frame), flight=flight, r=r, target=target, returned=tn is not None, attacker=tp.player)
                st['arrows'] = st['arrows'] if (tn is not None and tn.frame - fr <= 6) else None
                st['caption'] = (f"{NAME[tp.player]} attacks: the ball is in the air {flight:.2f} s. Circles on the map = how far a defender really moves in that time "
                                 f"({r:.1f} m), from where he stood")
        elif tp is not None and st['arrows'] is None:
            st['pair'] = tp.team; st['caption'] = f"{'Israel' if tp.team == 'ISR' else 'Brazil'} has the ball. tinted square = where each player stands; circles on the map = ground he can reach in 1 s"
        elif tp is None and st['arrows'] is None:
            st['caption'] = 'The rally starts (the serve is not filmed)'
        out[fr] = st
    return out


def cov_data(P, c):
    x0, x1 = None, None; pl_ = [p for p in TEAM if TEAM[p] == c['team'] and P.xy(c['at'], p)]
    if not pl_: return None
    left = np.mean([P.xy(c['at'], p)[0] for p in pl_]) < 8; x0, x1 = (0, 8) if left else (8, 16)
    cells = P.cells[(P.cells[:, 0] >= x0) & (P.cells[:, 0] < x1)]
    dist = np.min(np.stack([np.hypot(cells[:, 0] - P.xy(c['at'], p)[0], cells[:, 1] - P.xy(c['at'], p)[1]) for p in pl_]), 0)
    tin = None
    if c['target']:
        tin = min(np.hypot(c['target'][0] - P.xy(c['at'], p)[0], c['target'][1] - P.xy(c['at'], p)[1]) for p in pl_) <= c['r']
    return dict(players=pl_, x0=x0, x1=x1, unc=cells[dist > c['r']], pct=100 * (dist > c['r']).mean(), target_in=tin)


def video(P, fr, st, touch=None):
    base = Image.open(os.path.join(P.FD, f'{fr}.jpg')).convert('RGBA')
    ov = Image.new('RGBA', (1920 * K, 1080 * K)); d = ImageDraw.Draw(ov, 'RGBA'); f2 = P.V2.get(fr)
    xy = {p: P.xy(fr, p) for p in TEAM}
    c = st['cov'] if touch is None else None
    if c:
        cd = cov_data(P, c)
        if cd:
            for cx, cy in cd['unc']:
                q = P2([[cx - .125, cy - .125, 0], [cx + .125, cy - .125, 0], [cx + .125, cy + .125, 0], [cx - .125, cy + .125, 0]])
                d.polygon([tuple(v) for v in q], fill=(235, 45, 55, 38))
            for p in cd['players']:
                poly = clip_disc(*P.xy(c['at'], p), c['r'], cd['x0'], cd['x1']); q = P2(np.c_[poly, np.zeros(len(poly))])
                d.polygon([tuple(v) for v in q], fill=COL[c['team']] + (70,), outline=COL[c['team']] + (255,), width=2 * K)
            if c['target']:
                tq = P2([[*c['target'], 0]])[0]; col = (GREEN if cd['target_in'] else RED) + (255,)
                d.ellipse([tq[0] - 20 * K, tq[1] - 11 * K, tq[0] + 20 * K, tq[1] + 11 * K], outline=col, width=4 * K)
                pill(d, tq[0], tq[1] + 16 * K, 'ball arrives here', f(15 * K, True), INK, col, pad=5, anchor='mt')
    if st['pair'] and touch is None:
        ps_ = [p for p in TEAM if TEAM[p] == st['pair'] and xy[p]]
        if len(ps_) == 2:
            q = P2([[*xy[ps_[0]], 0], [*xy[ps_[1]], 0]]); col = COL[st['pair']]
            d.line([tuple(q[0]), tuple(q[1])], fill=col + (255,), width=5 * K)
            for e in q: d.ellipse([e[0] - 9 * K, e[1] - 5 * K, e[0] + 9 * K, e[1] + 5 * K], fill=col + (255,))
            m = (q[0] + q[1]) / 2; dist = np.hypot(xy[ps_[0]][0] - xy[ps_[1]][0], xy[ps_[0]][1] - xy[ps_[1]][1])
            pill(d, m[0], m[1] - 16 * K, f'{dist:.1f} m', f(22 * K, True), INK, col + (255,), anchor='mt')
    who = touch.player if touch is not None else st['arrows']
    if who:
        for part, letter, L in PARTS:
            g = P.bd.get((f2, who, part))
            if g is None: continue
            o = np.array([g.ox.mean(), g.oy.mean(), g.oz.mean()]); fv = np.array([g.fx.mean(), g.fy.mean(), 0]); fv /= (np.linalg.norm(fv) or 1)
            q = P2([o, o + fv * L]); arrow(d, q[0], q[1], (255, 255, 255, 245), 4 * K)
            t = q[1] + (q[1] - q[0]) / (np.linalg.norm(q[1] - q[0]) + 1e-6) * 16 * K
            d.ellipse([t[0] - 13 * K, t[1] - 13 * K, t[0] + 13 * K, t[1] + 13 * K], fill=COL[TEAM[who]] + (255,), outline=(0, 0, 0, 160), width=K)
            w = d.textlength(letter, font=f(16 * K, True)); d.text((t[0] - w / 2, t[1] - 10 * K), letter, font=f(16 * K, True), fill=INK)
    if touch is not None and xy[touch.player]:       # the toucher's distance to the net, at the touch
        x, y = xy[touch.player]; q = P2([[x, y, 0], [8, y, 0]])
        for k in range(14):
            a = q[0] + (q[1] - q[0]) * k / 14; b = q[0] + (q[1] - q[0]) * (k + .55) / 14; d.line([tuple(a), tuple(b)], fill=(255, 255, 255, 230), width=3 * K)
        m = q[0] + (q[1] - q[0]) * .5; pill(d, m[0], m[1] + 8 * K, f'{abs(8 - x):.1f} m to the net', f(16 * K, True), INK, (255, 255, 255, 235), pad=5, anchor='mt')
    pl.tags(d, P, fr); pl.ball(d, P, fr, label=True)
    if P.LAND and P.LAND_F and fr >= P.LAND_F:
        L = P2([[*P.LAND, 0]])[0]
        for s_ in (1, -1): d.line([(L[0] - 26 * K, L[1] - 13 * K * s_), (L[0] + 26 * K, L[1] + 13 * K * s_)], fill=RED + (255,), width=7 * K)
    if touch is not None and (fr, touch.player) in P.box.index:
        b = P.box.loc[(fr, touch.player)]; m = Image.new('L', base.size, 255); pad = 80
        ImageDraw.Draw(m).ellipse([b.x1 - pad, b.y1 - pad, b.x2 + pad, b.y2 + pad], fill=0)
        dark = Image.new('RGBA', base.size, (0, 0, 0, 0)); dark.putalpha(Image.composite(Image.new('L', base.size, 140), Image.new('L', base.size, 0), m.filter(ImageFilter.GaussianBlur(30))))
        base.alpha_composite(dark)
    base.alpha_composite(ov.resize((1920, 1080), Image.LANCZOS))
    return base.convert('RGB').resize((VW, VH), Image.LANCZOS)


def frame(P, fr, st, touch=None):
    img = Image.new('RGB', (W, H), BG); img.paste(video(P, fr, st, touch), (0, 0))
    d = ImageDraw.Draw(img, 'RGBA'); f2 = P.V2.get(fr)
    d.rectangle([VW, 0, W, VH], fill=PANEL); X = VW + 28
    d.text((X, 22), f'POINT {P.R}', font=f(38, True), fill=WHITE)
    x = X
    for txt, c_ in (('ISR', ISR), (f' {P.before[0]} – {P.before[1]} ', WHITE), ('BRA', BRA)):
        d.text((x, 74), txt, font=f(24, True), fill=c_); x += d.textlength(txt, font=f(24, True))
    if fr >= P.END and touch is None: d.text((x + 10, 74), f'→ {P.after[0]} – {P.after[1]}', font=f(24, True), fill=GREEN)
    d.line([(X, 118), (W - 28, 118)], fill=LINE, width=2); y = 138
    c = st['cov'] if touch is None else None
    if touch is not None:
        title = 'THE TOUCH'; pl.touch_panel(img, d, P, touch, X, y); d = ImageDraw.Draw(img, 'RGBA')
    elif c:
        title = 'COVERAGE AT THE ATTACK'; cd = cov_data(P, c)
        d.text((X, y), 'DEFENDING: ' + ('ISRAEL' if c['team'] == 'ISR' else 'BRAZIL'), font=f(14, True), fill=COL[c['team']]); y += 30
        if cd:
            keep = P.reach; P.reach = c['r']
            pl.minicourt(d, P, c['at'], X + 6, y + 8, 410, {0: dict(team=c['team'], players=cd['players'], unc=cd['unc'], x0=cd['x0'], x1=cd['x1'])})
            P.reach = keep
            y += 250
            rows = [('ball in the air', f"{c['flight']:.2f} s"), ('a defender moves about', f"{c['r']:.1f} m"), ('of the half out of reach', f"{cd['pct']:.0f}%"),
                    ('the ball went to', ('covered space' if cd['target_in'] else 'OPEN space') if cd['target_in'] is not None else '–'),
                    ('result', 'returned' if c['returned'] else 'point')]
            for lab, val in rows:
                d.text((X, y), lab, font=f(17), fill=DIM); vw = d.textlength(val, font=f(22, True))
                col = WHITE
                if lab == 'the ball went to': col = GREEN if cd['target_in'] else RED
                d.text((W - 30 - vw, y - 3), val, font=f(22, True), fill=col); d.line([(X, y + 32), (W - 30, y + 32)], fill=LINE); y += 44
        d.text((X, VH - 62), f'circle = {MOVE_SPEED} m/s × time in the air: the median', font=f(13), fill=FAINT)
        d.text((X, VH - 42), 'speed of defenders on 82 returned attacks', font=f(13), fill=FAINT)
    elif st['arrows']:
        p = st['arrows']; title = 'BODY DIRECTION'
        d.rounded_rectangle((X - 12, y - 6, W - 20, y + 46), 10, fill=COL[TEAM[p]]); d.text((X + 4, y + 2), NAME[p].upper(), font=f(28, True), fill=INK); y += 66
        d.text((X, y), 'ANGLE TO THE NET', font=f(13, True), fill=DIM); y += 28
        for part, letter, _ in PARTS:
            g = P.bd.get((f2, p, part)); a = abs(g.angle_to_net_deg.mean()) if g is not None else None
            d.ellipse([X, y, X + 34, y + 34], fill=COL[TEAM[p]]); w = d.textlength(letter, font=f(20, True)); d.text((X + 17 - w / 2, y + 5), letter, font=f(20, True), fill=INK)
            d.text((X + 48, y + 5), part, font=f(20), fill=WHITE)
            if a is None: d.text((X + 190, y + 5), 'not visible', font=f(16), fill=FAINT)
            if a is not None:
                d.text((X + 190, y + 2), f'{a:.0f}°', font=f(26, True), fill=WHITE)
                d.text((X + 280, y + 8), 'at the net' if a < 30 else ('half turned' if a < 60 else ('side-on' if a < 120 else 'back to net')), font=f(16), fill=DIM)
            y += 50
        y += 10
        for a_, t_ in (('0°', 'straight at the net'), ('90°', 'side-on'), ('180°', 'back to the net')):
            d.text((X, y), a_, font=f(17, True), fill=DIM); d.text((X + 70, y), t_, font=f(15), fill=FAINT); y += 26
    else:
        title = 'DISTANCES'; rows = []
        for p in TEAM:
            xy = P.xy(fr, p); q = P.pos.loc[(fr, p)] if (fr, p) in P.pos.index else None
            part = fmt(P.form.loc[(f2, TEAM[p])].distance, ' m') if (f2, TEAM[p]) in P.form.index else '–'
            rows.append((NAME[p], COL[TEAM[p]], [fmt(abs(8 - xy[0]) if xy else None, ' m'), part, fmt(q.speed if q is not None else None), fmt(q.run if q is not None else None, ' m')]))
        y = pl.table(d, X, y, ['PLAYER', 'TO NET', 'PARTNER', 'SPEED', 'RUN'], rows, [136, 78, 88, 84, 60], rh=54)
        y += 16
        for team in ('ISR', 'BRA'):
            if (f2, team) in P.form.index:
                r = P.form.loc[(f2, team)]
                d.text((X, y), 'Israel' if team == 'ISR' else 'Brazil', font=f(20, True), fill=COL[team]); d.text((X + 110, y), str(r.formation).replace('_', ' '), font=f(20, True), fill=WHITE)
                d.text((X, y + 28), f'front–back {r.depth_gap:.1f} m  ·  side–side {r.lateral_gap:.1f} m', font=f(15), fill=DIM); y += 70
    # ---- bottom strip
    d.rectangle([0, VH, W, H], fill=BG); d.line([(0, VH), (W, VH)], fill=LINE, width=2)
    d.text((36, VH + 22), title, font=f(34, True), fill=WHITE)
    cap = st['caption'] if touch is None else f"{NAME[touch.player]}: {touch.body_part} {touch.action}. Knee angles, trunk lean and the ball at the moment of the touch"
    d.text((36, VH + 78), cap, font=f(20), fill=DIM)
    x = 36; yy = VH + 150
    for t in P.T.itertuples():
        done = t.frame <= fr; now = (touch is not None and t.touch == touch.touch); c_ = COL[TEAM[t.player]]
        s_ = f"{NAME[t.player]}  {t.body_part} {t.action}"; w = d.textlength(s_, font=f(15, True)) + 24
        if x + w > W - 30: x = 36; yy += 52
        d.rounded_rectangle((x, yy, x + w, yy + 42), 10, fill=c_ if (done or now) else CARD, outline=WHITE if now else None, width=3)
        d.text((x + 12, yy + 11), s_, font=f(15, True), fill=INK if (done or now) else FAINT); x += w + 10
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
                         [f"Points {' and '.join(str(p.R) for p in pts)}", 'body direction before each touch  ·  the body at the touch  ·  distances  ·  coverage at every attack'], first)
    put(prev, 100)
    for P in pts:
        pln = plan(P)
        t0 = ps.title_card([(f'POINT {P.R}', 96, WHITE), (f'ISR {P.before[0]} – {P.before[1]} BRA  ·  {len(P.T)} touches', 32, ps.GOLD)], ['half speed, with a stop at every touch'], os.path.join(P.FD, f'{P.A}.jpg'))
        fade(prev, t0); put(t0, 60)
        im = frame(P, P.A, pln[P.A]); fade(t0, im)
        tf = {int(t.frame): t for t in P.T.itertuples()}
        for fr in range(P.A, P.B + 1):
            im = frame(P, fr, pln[fr]); put(im, 2)
            if fr in tf:
                fz = frame(P, fr, pln[fr], touch=tf[fr]); fade(im, fz, 6); put(fz, 62); fade(fz, im, 6)
            if fr == (P.LAND_F or P.B): put(im, 30)
            if fr % 50 == 0: print(P.R, fr, flush=True)
        end = ps.title_card([(f"POINT {'ISRAEL' if P.WIN == 'ISR' else 'BRAZIL'}", 84, ISR if P.WIN == 'ISR' else BRA),
                             (f"{NAME[P.LAST.player]}'s {P.LAST.body_part} {P.LAST.action}" + (f"  ·  lands in {P.pe.square}" if isinstance(P.pe.square, str) else ''), 34, WHITE),
                             (f'ISR {P.after[0]} – {P.after[1]} BRA', 40, ps.GOLD)], [], os.path.join(P.FD, f'{P.B}.jpg'))
        fade(im, end); put(end, 85); prev = end
    ff.stdin.close(); ff.wait(); print('wrote', out)


if __name__ == '__main__':
    if '--preview' in sys.argv:
        k = sys.argv.index('--preview'); R, fr = int(sys.argv[k + 1]), int(sys.argv[k + 2]); P = ps.Point(R); pln = plan(P)
        t = None
        if len(sys.argv) > k + 3: t = [x for x in P.T.itertuples() if int(x.frame) == fr][0]
        frame(P, fr, pln[fr], touch=t).save(os.path.join(S, f'sm_{R}_{fr}{"_t" if t else ""}.jpg'), quality=88)
    else:
        build(sys.argv[1], [int(x) for x in sys.argv[2:]])
