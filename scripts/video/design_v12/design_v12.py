"""Design v12 (עיצוב v12): the point as a coaching film. The picture fills the screen and the overlay changes with the play:
  LIVE       between touches: names, ball, thin grid, a small head fan per player.
  TECHNIQUE  just before and at a touch: the player on the ball, one graphic per body part
             (head = fan, chest = plate, knees = rings + arrow, feet = footprints), his distance to the net; at the
             pause the touch in three phases (preparation, contact, recovery).
  TACTICS    while an attack is in the air: reach of the defenders, open ground tinted on the sand, the spot the
             ball goes to, distance between the defenders.
Top right: a heat map of where each team has been in the point so far. Layers fade in and out, name tags are
smoothed, live play runs at full speed and analysis at half speed, and the point ends with a summary card.

usage (from the repo root):
  python scripts/video/design_v12/design_v12.py OUT.mp4 51
  python scripts/video/design_v12/design_v12.py --preview 51 11686 p     # p = paused at that touch; "0 end" = summary card
Needs video/main_camera_clean_v3.mp4 and data/pose/sapiens2/sapiens2_pose_v3_00000-13494.csv (git LFS)."""
import os, sys, subprocess
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import point_show as ps, dirs_v4 as dv
from point_show import TEAM, NAME, clip_disc

S = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'cache')
K = 2; W, H = 1920, 1080
BG, ISR, BRA, BALL, RISK = (16, 23, 34), (69, 149, 255), (54, 217, 160), (245, 188, 82), (255, 121, 95)
WHITE, DIM, FAINT = (240, 243, 248), (168, 178, 196), (112, 124, 146)
COL = {'ISR': ISR, 'BRA': BRA}; TNAME = {'ISR': 'Israel', 'BRA': 'Brazil'}
G3 = 8 / 3; MOVE_SPEED = 1.8; LEAD = 20
_F = {}


def f(n, w='r'):
    k = (int(n), w)
    if k not in _F: _F[k] = ImageFont.truetype('/usr/share/fonts/opentype/inter/Inter-%s.otf' % {'r': 'Regular', 'm': 'Medium', 's': 'SemiBold', 'b': 'Bold'}[w], int(n))
    return _F[k]


def P2(pts):
    pts = np.asarray(pts, float).reshape(-1, 3).copy(); pts[:, 2] = -pts[:, 2]; return ps.cam.project(pts) * K


def square_of(x, y):
    if not (0 <= x <= 16 and 0 <= y <= 8): return 'out'
    s = 'L' if x < 8 else 'R'; c = min(int((x - (0 if s == 'L' else 8)) // G3), 2); r = min(int(y // G3), 2); return f'{s}{r * 3 + c + 1}'


# ------------------------------------------------------------------ what to show when
def plan(P):
    T = list(P.T.itertuples()); st = {}
    for fr in range(P.A, P.B + 1):
        prev = [t for t in T if t.frame <= fr]; nxt = [t for t in T if t.frame > fr]; tp = prev[-1] if prev else None; tn = nxt[0] if nxt else None
        s = dict(mode='live', who=None, cov=None, tn=tn, tp=tp)
        if tp is not None and tp.action == 'attack':
            end = int(tn.frame) if tn is not None else (P.LAND_F or int(tp.frame) + 25)
            if fr <= end + 10 and not (tn is not None and tn.frame - fr <= 8):
                flight = (end - tp.frame) / 25; r = float(np.clip(MOVE_SPEED * flight, 0.8, 2.6))
                target = P.xy(int(tn.frame), tn.player) if tn is not None else P.LAND
                s.update(mode='tact', cov=dict(team='BRA' if tp.team == 'ISR' else 'ISR', at=int(tp.frame), flight=flight, r=r, target=target, returned=tn is not None, attacker=tp.player))
        if s['mode'] == 'live' and tn is not None and tn.frame - fr <= LEAD: s.update(mode='tech', who=tn.player)
        elif s['mode'] == 'live' and tp is not None and fr - tp.frame <= 6: s.update(mode='tech', who=tp.player)
        st[fr] = s
    fr_ = list(st)
    for fr in fr_:                                              # soft weights so layers fade instead of popping
        win = [st[g] for g in range(fr - 5, fr + 6) if g in st]
        st[fr]['wt'] = float(np.mean([x['mode'] == 'tech' for x in win])); st[fr]['wc'] = float(np.mean([x['mode'] == 'tact' for x in win]))
        near = sorted(win, key=lambda x: 0)                      # nearest frame that knows who / cov, for the fade
        st[fr]['who_f'] = st[fr]['who'] or next((x['who'] for d in range(1, 6) for x in [st.get(fr + d), st.get(fr - d)] if x and x['who']), None)
        st[fr]['cov_f'] = st[fr]['cov'] or next((x['cov'] for d in range(1, 6) for x in [st.get(fr - d), st.get(fr + d)] if x and x['cov']), None)
    return st


_SPAN = {}


def span(y):
    """x range of a court row whose projection is trustworthy: walk out from the net while the picture x keeps moving the same way"""
    k = round(float(y), 3)
    if k not in _SPAN:
        xs = np.arange(0, 16.001, 0.25); u = P2(np.c_[xs, np.full(len(xs), y), np.zeros(len(xs))])[:, 0] / K; mid = 32; lo, hi = mid, mid
        while lo > 0 and u[lo - 1] < u[lo] and u[lo - 1] > -500: lo -= 1
        while hi < len(xs) - 1 and u[hi + 1] > u[hi] and u[hi + 1] < W + 500: hi += 1
        _SPAN[k] = (xs[lo], xs[hi])
    return _SPAN[k]


_G = {}


def ground(step=4):
    """court x, y under every 4th pixel of the picture (rays from the camera to the sand); NaN above the court"""
    if 'g' not in _G:
        us, vs = np.meshgrid(np.arange(step / 2, W, step), np.arange(step / 2, H, step)); uv = np.c_[us.ravel(), vs.ravel()]
        g = dv.on_plane(uv, 0.0)[:, :2].reshape(us.shape + (2,)); g[vs < 330] = np.nan; _G['g'] = (g[..., 0], g[..., 1])
    return _G['g']


def cover(P, c):
    pl_ = [p for p in TEAM if TEAM[p] == c['team'] and P.xy(c['at'], p)]
    if not pl_: return None
    left = np.mean([P.xy(c['at'], p)[0] for p in pl_]) < 8; x0, x1 = (0, 8) if left else (8, 16)
    cells = P.cells[(P.cells[:, 0] >= x0) & (P.cells[:, 0] < x1)]
    dist = np.min(np.stack([np.hypot(cells[:, 0] - P.xy(c['at'], p)[0], cells[:, 1] - P.xy(c['at'], p)[1]) for p in pl_]), 0); cov = dist <= c['r']
    tin = None
    if c['target']: tin = bool(min(np.hypot(c['target'][0] - P.xy(c['at'], p)[0], c['target'][1] - P.xy(c['at'], p)[1]) for p in pl_) <= c['r'])
    return dict(players=pl_, x0=x0, x1=x1, unc=cells[~cov], pct=100 * cov.mean(), target_in=tin)


# ------------------------------------------------------------------ drawing on the pitch (K x supersampled)
def A(col, a, w=1.0):
    return tuple(col) + (int(max(0, min(255, a * w))),)


def grid(d, w):
    for xx in (G3, 2 * G3, 8 + G3, 8 + 2 * G3):
        d.line([tuple(v) for v in P2([[xx, 0, 0], [xx, 8, 0]])], fill=A(WHITE, 40 + 70 * w), width=K)
    for yy in (G3, 2 * G3):
        d.line([tuple(v) for v in P2([[0, yy, 0], [16, yy, 0]])], fill=A(WHITE, 40 + 70 * w), width=K)
    if w > 0.05:
        fo = f(13 * K, 's')
        for side, bx in (('L', 0), ('R', 8)):
            for ci in range(3):
                for ri in range(3):
                    nm = f'{side}{ri * 3 + ci + 1}'; cen = P2([[bx + (ci + .5) * G3, (ri + .5) * G3, 0]])[0]; tw = d.textlength(nm, font=fo)
                    d.text((cen[0] - tw / 2, cen[1] - 8 * K), nm, font=fo, fill=A(WHITE, 150, w))


def fan(d, o, v, R, half, a):
    """head: a soft fan of light"""
    a0 = np.arctan2(v[1], v[0])
    for i, (rr, al) in enumerate(((1.0, 52), (0.78, 62), (0.56, 74), (0.34, 88))):
        th = np.linspace(a0 - np.radians(half), a0 + np.radians(half), 14)
        pts = np.r_[[o], np.c_[o[0] + R * rr * np.cos(th), o[1] + R * rr * np.sin(th), np.full(14, o[2])]]
        d.polygon([tuple(p) for p in P2(pts)], fill=A(WHITE, al, a))
    edge = P2([o, o + np.array([np.cos(a0), np.sin(a0), 0]) * R])
    d.line([tuple(edge[0]), tuple(edge[1])], fill=A(WHITE, 200, a), width=int(1.5 * K))
    c = P2([o])[0]; d.ellipse([c[0] - 5 * K, c[1] - 5 * K, c[0] + 5 * K, c[1] + 5 * K], fill=A(BG, 255, a), outline=A(WHITE, 255, a), width=2 * K)


def plate(d, pts, v, a):
    """chest: a plate from the shoulder line, pushed forward"""
    l, r = np.array(pts[0]), np.array(pts[1]); m = (l + r) / 2; fwd = np.array([v[0], v[1], 0.]) * 0.42
    quad = [l, r, m + (r - m) * 0.55 + fwd, m + (l - m) * 0.55 + fwd]
    q = P2(quad); d.polygon([tuple(p) for p in q], fill=A(WHITE, 70, a), outline=A(WHITE, 235, a), width=int(1.5 * K))
    d.line([tuple(q[0]), tuple(q[1])], fill=A(WHITE, 255, a), width=3 * K)


def knees(d, pts, v, a, L=0.75, w=5):
    q = P2(pts); mid = np.mean(pts, 0); t = P2([mid, mid + np.array([v[0], v[1], 0.]) * L]); u = (t[1] - t[0]) / (np.linalg.norm(t[1] - t[0]) + 1e-6); n = np.array([-u[1], u[0]]); hs = w * K * 2.4
    head = [tuple(t[1]), tuple(t[1] - u * hs * 1.5 + n * hs * .8), tuple(t[1] - u * hs * 1.5 - n * hs * .8)]
    for colr, ex in ((A(BG, 150, a), 4 * K), (A(WHITE, 255, a), 0)):
        if len(q) > 1: d.line([tuple(q[0]), tuple(q[1])], fill=colr, width=int(w * K * .7 + ex))
        d.line([tuple(t[0]), tuple(t[1] - u * hs)], fill=colr, width=int(w * K * .7 + ex))
        if not ex: d.polygon(head, fill=colr)
    for c in q: d.ellipse([c[0] - 7 * K, c[1] - 7 * K, c[0] + 7 * K, c[1] + 7 * K], fill=A(BG, 255, a), outline=A(WHITE, 255, a), width=int(2.5 * K))


def footprint(d, pts, v, a):
    """a foot: a sole on the sand with a toe mark"""
    heel, toe = np.array(pts[0]), np.array(pts[1]); c = (heel + toe) / 2; c[2] = 0.0; u = np.array([v[0], v[1], 0.]); n = np.array([-v[1], v[0], 0.])
    th = np.linspace(0, 2 * np.pi, 20); sole = [c + u * 0.17 * np.cos(t) + n * 0.065 * np.sin(t) for t in th]
    d.polygon([tuple(p) for p in P2(sole)], fill=A(WHITE, 150, a), outline=A(BG, 190, a), width=K)
    tip = P2([c + u * 0.30, c + u * 0.21 + n * 0.07, c + u * 0.21 - n * 0.07]); d.polygon([tuple(p) for p in tip], fill=A(WHITE, 240, a))


def body(d, P, p, fr, a, full):
    e = dv.seg(P, p, fr, 'eyes')
    if e: fan(d, np.mean(e['o'], 0), e['v'], 1.9 if full else 0.9, 17 if full else 14, a * (1.0 if full else 0.6))
    if not full: return
    c = dv.seg(P, p, fr, 'chest'); k = dv.seg(P, p, fr, 'knees')
    for s in ('foot_l', 'foot_r'):
        ft = dv.seg(P, p, fr, s)
        if ft: footprint(d, ft['o'], ft['v'], a)
    if k: knees(d, k['o'], k['v'], a)
    if c: plate(d, c['o'], c['v'], a)


def dashed(d, a, b, col, n=16, w=2):
    for k in range(n):
        p = a + (b - a) * k / n; q = a + (b - a) * (k + .5) / n; d.line([tuple(p), tuple(q)], fill=col, width=w * K)


def tag(d, cx, top, text, fo, fg, bg, dot=None, pad=9, h=28, sub=None, subf=None, subc=None):
    w = d.textlength(text, font=fo) + pad * 2 * K + (16 * K if dot else 0) + (d.textlength(sub, font=subf) + 6 * K if sub else 0); x = cx - w / 2
    d.rounded_rectangle((x, top, x + w, top + h * K), 7 * K, fill=bg); x += pad * K
    if dot: d.ellipse([x, top + h * K / 2 - 4.5 * K, x + 9 * K, top + h * K / 2 + 4.5 * K], fill=dot); x += 16 * K
    d.text((x, top + (h * K - fo.size * 1.2) / 2), text, font=fo, fill=fg)
    if sub: d.text((x + d.textlength(text, font=fo) + 6 * K, top + (h * K - subf.size * 1.2) / 2), sub, font=subf, fill=subc)


SM = {}                                                   # smoothed tag anchors


def pitch(P, fr, s, pause=None):
    wt, wc = (1.0, 0.0) if pause is not None else (s['wt'], s['wc']); who = pause.player if pause is not None else s['who_f']; c = s['cov_f'] if pause is None else None
    src = Image.open(os.path.join(P.FD, f'{fr}.jpg')).convert('RGB'); dim = 0.94 - 0.2 * max(wt, wc)
    base = src.point(lambda v: int(v * dim)).convert('RGBA')
    if wt > 0.02 and who and (fr, who) in P.box.index:           # spotlight on the player on the ball
        b = P.box.loc[(fr, who)]; m = Image.new('L', (W // 4, H // 4), 0)
        ImageDraw.Draw(m).ellipse([(b.x1 - 150) / 4, (b.y1 - 130) / 4, (b.x2 + 150) / 4, (b.y2 + 110) / 4], fill=int(255 * wt))
        m = m.filter(ImageFilter.GaussianBlur(14)).resize((W, H)); base = Image.composite(src.convert('RGBA'), base, m)
    ov = Image.new('RGBA', (W * K, H * K)); d = ImageDraw.Draw(ov, 'RGBA'); xy = {p: P.xy(fr, p) for p in TEAM}
    grid(d, wc)
    cd = cover(P, c) if (c and wc > 0.02) else None
    if cd:                                                       # TACTICS: open ground, reach, where the ball goes
        gx, gy = ground(); ok = (gx >= cd['x0']) & (gx <= cd['x1']) & (gy >= 0) & (gy <= 8)       # open ground, found pixel by pixel on the sand
        dist = np.min(np.stack([np.hypot(gx - P.xy(c['at'], p)[0], gy - P.xy(c['at'], p)[1]) for p in cd['players']]), 0)
        m = Image.fromarray(((ok & (dist > c['r'])) * 255).astype(np.uint8)).resize((W, H), Image.BILINEAR).filter(ImageFilter.GaussianBlur(1.2))
        base.alpha_composite(Image.merge('RGBA', [Image.new('L', (W, H), v) for v in RISK] + [m.point(lambda v: int(v * 0.30 * wc))]))
        col = COL[c['team']]
        for p in cd['players']:
            poly = clip_disc(*P.xy(c['at'], p), c['r'], cd['x0'], cd['x1']); q = P2(np.c_[poly, np.zeros(len(poly))])
            d.polygon([tuple(v) for v in q], fill=A(col, 46, wc), outline=A(col, 235, wc), width=2 * K)
        pp = [p for p in cd['players'] if xy[p]]
        if len(pp) == 2:
            q = P2([[*xy[pp[0]], 0], [*xy[pp[1]], 0]]); dashed(d, q[0], q[1], A(WHITE, 200, wc), n=12)
            dist = np.hypot(xy[pp[0]][0] - xy[pp[1]][0], xy[pp[0]][1] - xy[pp[1]][1]); m = (q[0] + q[1]) / 2
            tag(d, m[0], m[1] - 13 * K, f'{dist:.1f} m apart', f(14 * K, 's'), A(WHITE, 255, wc), A(BG, 215, wc), h=26)
        if c['target']:
            tq = P2([[*c['target'], 0]])[0]; open_ = cd['target_in'] is False; tc = RISK if open_ else WHITE
            d.ellipse([tq[0] - 22 * K, tq[1] - 12 * K, tq[0] + 22 * K, tq[1] + 12 * K], outline=A(tc, 255, wc), width=4 * K)
            tag(d, tq[0], tq[1] + 17 * K, 'ball goes here · open ground' if open_ else 'ball goes here · within reach', f(14 * K, 's'), A(BG if open_ else WHITE, 255, wc), A(RISK if open_ else BG, 235, wc), h=26)
    if wt > 0.02 and who and xy[who] and (fr, who) in P.box.index:   # TECHNIQUE: distance to the net of the player on the ball
        x, y = xy[who]; q = P2([[x, y, 0], [8, y, 0]]); dashed(d, q[0], q[1], A(WHITE, 210, wt))
        m = q[0] + (q[1] - q[0]) * .55; tag(d, m[0], m[1] + 6 * K, f'{abs(8 - x):.1f} m to the net', f(14 * K, 's'), A(WHITE, 255, wt), A(BG, 215, wt), h=26)
    for p in TEAM:                                               # body directions: full for the player on the ball, a small head fan for the rest
        if (fr, p) not in P.box.index: continue
        full = p == who and wt > 0.02
        body(d, P, p, fr, wt if full else 0.75, full)
    if fr in P.bpx.index:                                        # ball: trail + ring
        pts = [P.bpx.loc[g, ['center_x', 'center_y']].values * K for g in range(fr - 12, fr + 1) if g in P.bpx.index]
        for k in range(1, len(pts)): d.line([tuple(pts[k - 1]), tuple(pts[k])], fill=A(BALL, 30 + 16 * k), width=int((1.5 + k * .35) * K))
        bx, by = pts[-1]; d.ellipse([bx - 20 * K, by - 20 * K, bx + 20 * K, by + 20 * K], outline=A(BALL, 255), width=3 * K)
    if P.LAND and P.LAND_F and fr >= P.LAND_F:
        L = P2([[*P.LAND, 0]])[0]
        for s_ in (1, -1): d.line([(L[0] - 22 * K, L[1] - 11 * K * s_), (L[0] + 22 * K, L[1] + 11 * K * s_)], fill=A(RISK, 255), width=6 * K)
    for p in TEAM:                                               # name tags, smoothed so they don't shake
        if (fr, p) not in P.box.index: continue
        b = P.box.loc[(fr, p)]; tgt = np.array([(b.x1 + b.x2) / 2, b.y1]); old = SM.get(p)
        cur = tgt if (old is None or np.linalg.norm(tgt - old) > 60) else old + (tgt - old) * 0.35; SM[p] = cur
        act = p == who and wt > 0.5; sq = square_of(*xy[p]) if xy[p] else ''
        tag(d, cur[0] * K, cur[1] * K - (44 if act else 38) * K, NAME[p], f((18 if act else 15) * K, 'b' if act else 's'), A(BG if act else WHITE, 255), A(WHITE if act else BG, 240 if act else 205),
            dot=A(COL[TEAM[p]], 255), h=30 if act else 26, sub=sq, subf=f((14 if act else 12) * K, 'm'), subc=A((70, 80, 100) if act else DIM, 255))
    base.alpha_composite(ov.resize((W, H), Image.LANCZOS)); return base, who, cd


# ------------------------------------------------------------------ HUD (drawn at 1x on the finished picture)
def card(img, box, r=18, a=222):
    x0, y0, x1, y1 = [int(v) for v in box]; reg = img.crop((x0, y0, x1, y1)).filter(ImageFilter.GaussianBlur(14))
    m = Image.new('L', (x1 - x0, y1 - y0), 0); ImageDraw.Draw(m).rounded_rectangle((0, 0, x1 - x0, y1 - y0), r, fill=255)
    tint = Image.new('RGBA', reg.size, BG + (a,)); reg = Image.alpha_composite(reg.convert('RGBA'), tint); img.paste(reg, (x0, y0), m)
    ImageDraw.Draw(img, 'RGBA').rounded_rectangle((x0, y0, x1, y1), r, outline=(255, 255, 255, 34), width=1)


def modes(d, img, wt, wc, R):
    x0, y0 = W // 2 - 250, 26; card(img, (x0, y0, x0 + 500, y0 + 46), 23, 205); d = ImageDraw.Draw(img, 'RGBA')
    d.text((x0 + 20, y0 + 13), f'POINT {R}', font=f(16, 'b'), fill=WHITE); x = x0 + 122
    for lab, w in (('LIVE', max(0, 1 - wt - wc)), ('TECHNIQUE', wt), ('TACTICS', wc)):
        tw = d.textlength(lab, font=f(14, 'b')) + 26
        if w > 0.02: d.rounded_rectangle((x, y0 + 8, x + tw, y0 + 38), 15, fill=WHITE + (int(255 * w),))
        mix = tuple(int(DIM[i] + (BG[i] - DIM[i]) * w) for i in range(3)); d.text((x + 13, y0 + 14), lab, font=f(14, 'b'), fill=mix); x += tw + 6
    return d


def timeline(d, img, P, fr, pause=None):
    g = Image.new('RGBA', (W, 110)); gd = ImageDraw.Draw(g)
    for i in range(110): gd.line([(0, i), (W, i)], fill=BG + (int(205 * (i / 110) ** 1.4),))
    img.alpha_composite(g, (0, H - 110)); d = ImageDraw.Draw(img, 'RGBA'); x0, x1, y = 70, W - 70, H - 38
    px = lambda g_: x0 + (x1 - x0) * (g_ - P.A) / max(1, P.B - P.A)
    d.line([(x0, y), (x1, y)], fill=WHITE + (60,), width=3); d.line([(x0, y), (px(fr), y)], fill=WHITE + (235,), width=3)
    for i, t in enumerate(P.T.itertuples()):
        done = t.frame <= fr; now = pause is not None and t.touch == pause.touch; c = COL[TEAM[t.player]]; r = 9 if t.action == 'attack' else 6
        if now: d.ellipse([px(t.frame) - r - 6, y - r - 6, px(t.frame) + r + 6, y + r + 6], outline=WHITE, width=2)
        d.ellipse([px(t.frame) - r, y - r, px(t.frame) + r, y + r], fill=c if done else BG, outline=c, width=2)
        if now or (done and t.frame == max(x.frame for x in P.T.itertuples() if x.frame <= fr)):
            lab = f"{NAME[t.player]} · {t.body_part} {t.action}"; tw = d.textlength(lab, font=f(15, 's')); xx = float(np.clip(px(t.frame) - tw / 2, 20, W - tw - 20))
            d.text((xx, y - 36), lab, font=f(15, 's'), fill=WHITE)
    return d


_H = {}


def heat_card(d, img, P, fr, c, cd, wc):
    """top right: where the players have been so far in the point (heat map seen from above), with where they are now"""
    if 'acc' not in _H:                                         # running count of positions on a 0.25 m grid, per team
        acc = {}; cur = {t: np.zeros((32, 64)) for t in ('ISR', 'BRA')}
        for g in range(P.A, P.B + 1):
            for p in TEAM:
                q = P.xy(g, p)
                if q and 0 <= q[0] < 16 and 0 <= q[1] < 8: cur[TEAM[p]][int(q[1] * 4), int(q[0] * 4)] += 1
            acc[g] = {t: v.copy() for t, v in cur.items()}
        _H['acc'] = acc
    x0, y0, w = W - 400, 150, 360; mw = w - 40; mh = mw // 2; h = 58 + mh + (86 if (cd and wc > 0.05) else 40); card(img, (x0, y0, x0 + w, y0 + h)); d = ImageDraw.Draw(img, 'RGBA')
    d.text((x0 + 20, y0 + 16), 'HEAT MAP', font=f(13, 'b'), fill=WHITE); d.text((x0 + 20 + d.textlength('HEAT MAP  ', font=f(13, 'b')), y0 + 16), 'where each team has been in this point', font=f(13), fill=DIM)
    mx, my = x0 + 20, y0 + 46; cc = lambda X, Y: (mx + X / 16 * mw, my + Y / 8 * mh)
    court = Image.new('RGBA', (mw, mh), (26, 35, 50, 255))
    for t in ('ISR', 'BRA'):
        a = _H['acc'][fr][t]
        if a.max() > 0:
            m = Image.fromarray((np.clip(a / a.max(), 0, 1) * 255).astype(np.uint8)).resize((mw, mh), Image.BICUBIC).filter(ImageFilter.GaussianBlur(9))
            arr = np.asarray(m, float); arr = (arr / max(arr.max(), 1)) ** 0.55
            court.alpha_composite(Image.merge('RGBA', [Image.new('L', (mw, mh), v) for v in COL[t]] + [Image.fromarray((arr * 235).astype(np.uint8))]))
    img.paste(court.convert('RGB'), (mx, my)); d = ImageDraw.Draw(img, 'RGBA')
    for i in range(1, 6): d.line([cc(i * G3, 0), cc(i * G3, 8)], fill=WHITE + (38,), width=1)
    for j in (1, 2): d.line([cc(0, j * G3), cc(16, j * G3)], fill=WHITE + (38,), width=1)
    d.rectangle([mx, my, mx + mw, my + mh], outline=WHITE + (110,), width=1); d.line([cc(8, -0.25), cc(8, 8.25)], fill=WHITE, width=3)
    if cd and wc > 0.05:                                        # tactics: reach of the defenders and where the ball goes
        for p in cd['players']:
            poly = clip_disc(*P.xy(c['at'], p), c['r'], cd['x0'], cd['x1']); d.line([cc(*v) for v in poly] + [cc(*poly[0])], fill=WHITE + (int(220 * wc),), width=2)
        if c['target']: px_, py_ = cc(*np.clip(c['target'], [0, 0], [16, 8])); d.ellipse([px_ - 7, py_ - 7, px_ + 7, py_ + 7], outline=BALL + (int(255 * wc),), width=3)
    for p in TEAM:
        q = P.xy(fr, p)
        if q:
            px_, py_ = cc(*np.clip(q, [0, 0], [16, 8])); d.ellipse([px_ - 7, py_ - 7, px_ + 7, py_ + 7], fill=COL[TEAM[p]], outline=BG, width=2)
            tw = d.textlength(NAME[p][0], font=f(10, 'b')); d.text((px_ - tw / 2, py_ - 6), NAME[p][0], font=f(10, 'b'), fill=BG)
    yy = my + mh + 10
    for i, t in enumerate(('ISR', 'BRA')):
        xx = x0 + 20 + i * 96; d.rounded_rectangle((xx, yy + 3, xx + 12, yy + 15), 3, fill=COL[t]); d.text((xx + 18, yy), TNAME[t], font=f(13, 's'), fill=WHITE)
    d.text((x0 + 212, yy), 'brighter = more time', font=f(13), fill=DIM)
    if cd and wc > 0.05:
        open_ = cd['target_in'] is False; a_ = int(255 * wc)
        d.text((x0 + 20, yy + 26), f"{TNAME[c['team']]} reaches {cd['pct']:.0f}% of its half", font=f(14, 's'), fill=WHITE + (a_,))
        if cd['target_in'] is not None: t = 'the ball goes to open ground' if open_ else 'the ball goes to ground within reach'; d.text((x0 + 20, yy + 48), t, font=f(14, 's'), fill=(RISK if open_ else DIM) + (a_,))
    return d


def crop_of(P, fr, p, size):
    if (fr, p) not in P.box.index: return None
    b = P.box.loc[(fr, p)]; cx, cy = (b.x1 + b.x2) / 2, (b.y1 + b.y2) / 2; s = max(b.x2 - b.x1, b.y2 - b.y1) * 1.25 + 30
    return Image.open(os.path.join(P.FD, f'{fr}.jpg')).convert('RGB').crop((int(cx - s / 2), int(cy - s / 2), int(cx + s / 2), int(cy + s / 2))).resize((size, size), Image.LANCZOS)


def phases(img, P, t):
    """the touch in three phases, bottom left"""
    fr = int(t.frame); p = t.player; Z = 236; w = 3 * Z + 2 * 14 + 48; y0 = H - 110 - Z - 132; x0 = 40
    if (fr, p) in P.box.index:                                   # keep the card off the player it describes
        b = P.box.loc[(fr, p)]; hit = lambda xx: not (b.x2 + 60 < xx or b.x1 - 60 > xx + w or b.y2 + 40 < y0)
        x0 = next((xx for xx in (40, W - w - 40, W // 2 - w // 2) if not hit(xx)), 40)
    card(img, (x0, y0, x0 + w, y0 + Z + 122)); d = ImageDraw.Draw(img, 'RGBA')
    tb = P.TB.loc[t.touch] if t.touch in P.TB.index else None; to = P.TO.loc[t.touch] if t.touch in P.TO.index else None; sv = lambda v: v if isinstance(v, str) else None
    arr = (sv(tb.stance_label) or sv(tb.stance) or '') if tb is not None else ''
    arr = {'set': 'standing still', 'moving': 'on the move', 'jump': 'in the air', 'air': 'in the air', 'one_foot': 'on one foot'}.get(arr, arr or '–')
    fa, fb = max(P.A, fr - 10), min(P.B, fr + 10); sp = lambda g: (f"{P.pos.loc[(g, p)].speed:.1f} m/s" if (g, p) in P.pos.index and np.isfinite(P.pos.loc[(g, p)].speed) else '–')
    nx = P.nxt.get(fr); kn = f"{tb.knee_l:.0f}° / {tb.knee_r:.0f}°" if tb is not None and np.isfinite([tb.knee_l, tb.knee_r]).all() else '–'
    cols = [('PREPARATION', fa, f'arrives {arr}', f'moving at {sp(fa)}'),
            ('CONTACT', fr, f"{t.body_part}{' ' + t.limb_side if isinstance(t.limb_side, str) else ''} · ball at {t.ball_height_m:.2f} m", f'knee bend L / R  {kn}'),
            ('RECOVERY', fb, f"ball in the air {(nx - fr) / 25:.2f} s" if nx else 'last touch of the point', f"result: {str(to.quality).replace('_', ' ')}" if to is not None else '')]
    c = COL[TEAM[p]]
    for i, (lab, g, l1, l2) in enumerate(cols):
        x = x0 + 24 + i * (Z + 14); z = crop_of(P, g, p, Z); mid = i == 1
        d.text((x, y0 + 16), lab, font=f(13, 'b'), fill=WHITE if mid else DIM)
        if z is not None:
            m = Image.new('L', (Z, Z), 0); ImageDraw.Draw(m).rounded_rectangle((0, 0, Z, Z), 12, fill=255); img.paste(z, (x, y0 + 40), m); d = ImageDraw.Draw(img, 'RGBA')
        d.rounded_rectangle((x, y0 + 40, x + Z, y0 + 40 + Z), 12, outline=c + (255,) if mid else WHITE + (60,), width=3 if mid else 1)
        d.text((x, y0 + Z + 50), l1, font=f(15, 's'), fill=WHITE); d.text((x, y0 + Z + 72), l2, font=f(14), fill=DIM)
    return d


def frame(P, fr, s, pause=None):
    img, who, cd = pitch(P, fr, s, pause); d = ImageDraw.Draw(img, 'RGBA'); wt, wc = (1.0, 0.0) if pause is not None else (s['wt'], s['wc'])
    d = modes(d, img, wt, wc, P.R); d = timeline(d, img, P, fr, pause)
    d = heat_card(d, img, P, fr, s['cov_f'] if pause is None else None, cd, wc if pause is None else 0)
    if pause is not None: phases(img, P, pause)
    return img.convert('RGB')


def text_card(lines, bg, dimv=0.3):
    img = Image.open(bg).convert('RGB').filter(ImageFilter.GaussianBlur(8)).point(lambda v: int(v * dimv)); d = ImageDraw.Draw(img, 'RGBA'); y = H / 2 - sum(s_ * 1.5 for _, s_, _, _ in lines) / 2
    for t, sz, col, wgt in lines:
        tw = d.textlength(t, font=f(sz, wgt)); d.text((W / 2 - tw / 2, y), t, font=f(sz, wgt), fill=col); y += sz * 1.5
    return img


def summary(P, st):
    """the last attack as a lesson"""
    t = P.LAST; fr = int(t.frame); c = st[min(fr + 2, P.B)]['cov'] or st[fr]['cov_f']; cd = cover(P, c) if c else None; win = P.WIN
    img = Image.open(os.path.join(P.FD, f'{P.B}.jpg')).convert('RGB').filter(ImageFilter.GaussianBlur(10)).point(lambda v: int(v * 0.28)); d = ImageDraw.Draw(img, 'RGBA')
    x0, y0, w = W / 2 - 520, 170, 1040; card(img, (x0, y0, x0 + w, y0 + 740), 26, 235); d = ImageDraw.Draw(img, 'RGBA')
    d.text((x0 + 56, y0 + 44), f'POINT {P.R} · FINAL {str(t.action).upper()}', font=f(16, 'b'), fill=DIM)
    d.text((x0 + 56, y0 + 76), f"POINT {TNAME[win].upper()}", font=f(64, 'b'), fill=COL[win])
    sq = P.pe.square if isinstance(P.pe.square, str) else None
    d.text((x0 + 56, y0 + 168), f"{NAME[t.player]} · {t.body_part} {t.action}" + (f" · lands in {sq}" if sq else '') + f"   ISR {P.after[0]} – {P.after[1]} BRA", font=f(22, 's'), fill=WHITE)
    stats = [('TOUCH HEIGHT', f'{t.ball_height_m:.2f} m'), ('FLIGHT TIME', f"{c['flight']:.2f} s" if c else '–'), (f"{TNAME[c['team']].upper()} COVERAGE, BY THE MODEL" if c else 'COVERAGE', f"{cd['pct']:.0f}%" if cd else '–')]
    cw = (w - 112 - 40) / 3
    for i, (lab, val) in enumerate(stats):
        x = x0 + 56 + i * (cw + 20); d.rounded_rectangle((x, y0 + 236, x + cw, y0 + 380), 16, fill=(26, 35, 50, 255)); d.text((x + 22, y0 + 256), lab, font=f(13, 'b'), fill=DIM); d.text((x + 22, y0 + 290), val, font=f(52, 'b'), fill=WHITE)
    d.text((x0 + 56, y0 + 420), 'WHAT TO LEARN', font=f(13, 'b'), fill=BALL)
    if cd and cd['target_in'] is not None and sq:
        msg = [f"The ball was sent to {sq}, ground the model marked as open:", f"no {TNAME[c['team']]} defender could reach it in the {c['flight']:.2f} s it was in the air."] if not cd['target_in'] else [f"The ball was sent to {sq}, ground the model marked as within reach,", 'but the defence did not get to it in time.']
    else: msg = ['The point ended on this touch.']
    for i, m in enumerate(msg): d.text((x0 + 56, y0 + 452 + i * 38), m, font=f(26, 's'), fill=WHITE)
    n = len(P.T); att = sum(1 for x in P.T.itertuples() if x.action == 'attack')
    d.text((x0 + 56, y0 + 560), f'{n} touches · {att} attacks · {(P.B - P.A) / 25:.1f} s of play', font=f(18), fill=DIM)
    d.line([(x0 + 56, y0 + 640), (x0 + w - 56, y0 + 640)], fill=WHITE + (40,), width=1)
    d.text((x0 + 56, y0 + 660), 'Reach in the model = time the ball is in the air × 1.8 m/s, from where each defender stood at the attack.', font=f(15), fill=FAINT)
    d.text((x0 + 56, y0 + 684), 'A reading of the model shown in this video, not an independent check of it.', font=f(15), fill=FAINT)
    return img


def build(out, R):
    P = ps.Point(R); st = plan(P)
    ff = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', '25', '-i', '-', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '18',
                           '-preset', 'medium', '-movflags', '+faststart', out], stdin=subprocess.PIPE)
    put = lambda im, n=1: [ff.stdin.write(im.tobytes()) for _ in range(n)]
    def fade(a, b, n=8):
        for i in range(n): put(Image.blend(a, b, (i + 1) / n))
    op = text_card([(f'POINT {R}', 92, WHITE, 'b'), (f'Israel {P.before[0]} – {P.before[1]} Brazil · Graz 2022 final', 26, DIM, 'm')], os.path.join(P.FD, f'{P.A}.jpg'))
    put(op, 55); im = frame(P, P.A, st[P.A]); fade(op, im, 10)
    tf = {int(t.frame): t for t in P.T.itertuples()}
    for fr in range(P.A, P.B + 1):
        s = st[fr]; im = frame(P, fr, s); put(im, 1 if (s['wt'] < 0.15 and s['wc'] < 0.15) else 2)       # live at full speed, analysis at half speed
        if fr in tf:
            t = tf[fr]; fz = frame(P, fr, s, pause=t); key = t.action == 'attack' or t.touch == P.LAST.touch
            fade(im, fz, 8); put(fz, 95 if key else 50); fade(fz, im, 8)
        if fr == (P.LAND_F or P.B): put(im, 20)
        if fr % 50 == 0: print(R, fr, flush=True)
    end = summary(P, st); fade(im, end, 12); put(end, 150)
    ff.stdin.close(); ff.wait(); print('wrote', out)


if __name__ == '__main__':
    if '--preview' in sys.argv:
        k = sys.argv.index('--preview'); R, fr = int(sys.argv[k + 1]), int(sys.argv[k + 2]); P = ps.Point(R); st = plan(P)
        if len(sys.argv) > k + 3 and sys.argv[k + 3] == 'end': summary(P, st).save(os.path.join(S, f'v12_{R}_end.jpg'), quality=90)
        else:
            t = [x for x in P.T.itertuples() if int(x.frame) == fr][0] if len(sys.argv) > k + 3 else None
            frame(P, fr, st[fr], pause=t).save(os.path.join(S, f'v12_{R}_{fr}{"_p" if t else ""}.jpg'), quality=90)
    else:
        build(sys.argv[1], int(sys.argv[2]))
