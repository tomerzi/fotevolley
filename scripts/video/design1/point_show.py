"""Presentation video: points with every measurement drawn on the footage and on the players.
usage: python point_show.py OUT.mp4 R1 [R2 ...] [--preview R FRAME ...]"""
import os, subprocess, sys, json
import numpy as np, pandas as pd
from PIL import Image, ImageDraw, ImageFont, ImageFilter

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..'))
S = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'cache'); os.makedirs(S, exist_ok=True)   # frames and previews, not tracked
os.chdir(REPO); sys.path.insert(0, 'scripts/ball_height')
from traj import Camera
cam = Camera()
W, H, K = 1920, 1080, 2                     # overlay drawn at K x resolution, then downscaled (antialiasing)
_F = {}
def f(n, b=False):
    k = (n, b)
    if k not in _F: _F[k] = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans%s.ttf' % ('-Bold' if b else ''), int(n))
    return _F[k]
WHITE, DIM, INK = (240, 243, 248), (165, 175, 195), (14, 18, 26)
ISR, BRA, RED, GREEN, GOLD, ORANGE, CYAN, PINK = (64, 140, 255), (250, 204, 21), (239, 68, 68), (34, 197, 94), (255, 214, 102), (251, 146, 60), (94, 234, 212), (244, 114, 182)
TEAM = {'Ron_Ben_Ishay': 'ISR', 'Maor_Haas': 'ISR', 'Franklin': 'BRA', 'Hiltinho': 'BRA'}
NAME = {'Ron_Ben_Ishay': 'Ron', 'Maor_Haas': 'Maor', 'Franklin': 'Franklin', 'Hiltinho': 'Hiltinho'}
COL = {'ISR': ISR, 'BRA': BRA}
CODE = {'ISR_A': 'Ron_Ben_Ishay', 'ISR_B': 'Maor_Haas', 'BRA_A': 'Franklin', 'BRA_B': 'Hiltinho'}
RAYS = [('eyes', WHITE, 1.5), ('shoulders', None, 1.25), ('knees', ORANGE, 1.0), ('feet', GREEN, 0.85)]
REACH_T = 0.8
JN = ['left_shoulder', 'right_shoulder', 'left_hip', 'right_hip', 'left_knee', 'right_knee', 'left_ankle', 'right_ankle']
SAP = None


def sapiens():
    global SAP
    if SAP is None:
        cols = ['frame', 'player'] + [f'{j}_{c}' for j in JN for c in 'xys']
        SAP = pd.concat(c for c in pd.read_csv('data/pose/sapiens2/sapiens2_pose_v3_00000-13494.csv', usecols=cols, chunksize=40000))
        SAP['player'] = SAP.player.map(lambda s: CODE.get(s, s)); SAP = SAP.set_index(['frame', 'player'])
    return SAP


class Point:
    def __init__(self, R):
        self.R = R
        ral = pd.read_csv('data/points/rallies_v3video.csv').set_index('rally').loc[R]
        self.A, self.B, self.dur = int(ral.start_frame), int(ral.end_frame), float(ral.duration_sec)
        fm = pd.read_csv('data/mappings/frame_mapping_v3.csv'); fm = fm[~fm.deleted]; self.V2 = dict(zip(fm.v3_frame, fm.v2_frame)); inv = {v: k for k, v in self.V2.items()}
        onc = pd.read_csv('data/points/rallies_on_court.csv').set_index('rally')
        self.pe = pd.read_csv('data/points/point_end_verified.csv').set_index('point').loc[R]
        prev = onc.loc[R - 1] if R - 1 in onc.index and onc.at[R - 1, 'set'] == onc.at[R, 'set'] else None
        self.before = (int(prev.ISR_on_court), int(prev.BRA_on_court)) if prev is not None else (0, 0)
        self.after = (int(onc.at[R, 'ISR_on_court']), int(onc.at[R, 'BRA_on_court'])); self.set = int(onc.at[R, 'set'])
        A, B = self.A, self.B
        box = pd.read_csv('data/boxes/player_boxes_v3video.csv'); self.box = box[box.frame.between(A, B)].set_index(['frame', 'player'])
        bpx = pd.read_csv('data/boxes/ball_boxes_v3video.csv'); self.bpx = bpx[bpx.frame.between(A, B) & bpx.center_x.notna()].set_index('frame')
        bh = pd.read_csv('data/analysis/ball_height_v2.csv'); self.bh = bh.set_index('frame')
        pos = pd.read_csv('data/analysis/player_positions_v3.csv'); pos = pos[pos.frame.between(A, B)].copy()
        pos['run'] = (pos.speed.fillna(0) / 25).groupby(pos.player).cumsum(); self.pos = pos.set_index(['frame', 'player'])
        v2a, v2b = self.V2[A], self.V2[B]
        bd = pd.read_csv('data/analysis/body_direction_full_match.csv'); bd = bd[bd.frame.between(v2a, v2b)]
        self.bd = {k: g for k, g in bd.groupby(['frame', 'player', 'part'])}
        form = pd.read_csv('data/analysis/formation_frames.csv'); self.form = form[form.v2_frame.between(v2a, v2b)].set_index(['v2_frame', 'team'])
        tm = pd.read_csv('data/contacts/touches_master.csv')
        self.T = tm[(tm.rally == R) & (tm.kind == 'player') & tm.in_play].sort_values('frame').reset_index(drop=True)
        idx = lambda p: pd.read_csv(p).drop_duplicates('touch').set_index('touch')
        self.TO, self.TB, self.TS, self.CS, self.SQ = (idx('data/analysis/touch_outcomes.csv'), idx('data/analysis/touch_body.csv'), idx('data/analysis/touch_speed_v3.csv'),
                                                     idx('data/analysis/chest_stance_v3.csv'), idx('data/analysis/set_quality.csv'))
        m = json.load(open('data/analysis/coverage_reach.json'))['model']; self.reach = m['reach'] + m['speed'] * (REACH_T - m['react'])
        self.LAST = self.T.iloc[-1]; self.END = int(self.LAST.frame); self.WIN = self.pe.winner
        self.LAND = (float(self.pe.x), float(self.pe.y)) if pd.notna(self.pe.x) else None
        self.LAND_F = inv.get(int(self.pe.frame)) if pd.notna(self.pe.frame) else None
        self.nxt = {int(t.frame): (int(self.T.frame.iloc[i + 1]) if i + 1 < len(self.T) else None) for i, t in enumerate(self.T.itertuples())}
        g = np.arange(0.125, 16, 0.25); gy = np.arange(0.125, 8, 0.25); self.cells = np.array([(x, y) for y in gy for x in g])
        # ball speed (court metres per second) from the fitted 3-D path
        self.bspeed = {}
        for fr in range(A, B + 1):
            a, b = self.V2.get(fr - 1), self.V2.get(fr + 1)
            if a in self.bh.index and b in self.bh.index:
                p, q = self.bh.loc[a], self.bh.loc[b]
                if np.isfinite([p.court_x_m, q.court_x_m, p.height_m, q.height_m]).all():
                    self.bspeed[fr] = float(np.linalg.norm([q.court_x_m - p.court_x_m, q.court_y_m - p.court_y_m, q.height_m - p.height_m]) * 12.5)
        self.FD = os.path.join(S, f'full_frames_{R}')
        if len([x for x in os.listdir(self.FD) if x.endswith('.jpg')]) if os.path.isdir(self.FD) else 0 < B - A + 1:
            os.makedirs(self.FD, exist_ok=True); tmp = os.path.join(self.FD, 'tmp_%04d.jpg')
            subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', 'video/main_camera_clean_v3.mp4', '-vf', f"select='between(n,{A},{B})'", '-vsync', '0', '-q:v', '2', tmp], check=True)
            for i in range(B - A + 1): os.replace(os.path.join(self.FD, 'tmp_%04d.jpg' % (i + 1)), os.path.join(self.FD, f'{A + i}.jpg'))

    def xy(self, fr, p):
        if (fr, p) in self.pos.index:
            q = self.pos.loc[(fr, p)]
            if np.isfinite(q.x): return float(q.x), float(q.y)
        return None


def P2(pts):   # court metres (x, y, z up) -> overlay pixels
    pts = np.asarray(pts, float).reshape(-1, 3).copy(); pts[:, 2] = -pts[:, 2]
    return cam.project(pts) * K


def pill(d, x, y, text, font, fg, bg, pad=7, r=10, anchor='lt'):
    w = d.textlength(text, font=font); h = font.size * 1.25
    if anchor == 'mt': x -= (w + 2 * pad) / 2
    d.rounded_rectangle((x, y, x + w + 2 * pad, y + h + pad), r, fill=bg); d.text((x + pad, y + pad * .45), text, font=font, fill=fg)
    return w + 2 * pad


def arrow(d, a, b, col, w):
    d.line([tuple(a), tuple(b)], fill=col, width=int(w))
    v = np.array(b) - np.array(a); L = np.linalg.norm(v)
    if L < 6: return
    u = v / L; n = np.array([-u[1], u[0]]); s = max(10, w * 3.2)
    d.polygon([tuple(b), tuple(b - u * s * 1.6 + n * s * .7), tuple(b - u * s * 1.6 - n * s * .7)], fill=col)


def angle(a, b, c):
    v1, v2 = np.array(a) - np.array(b), np.array(c) - np.array(b)
    return float(np.degrees(np.arccos(np.clip(v1 @ v2 / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9), -1, 1))))


def clip_disc(cx, cy, r, x0, x1):
    th = np.linspace(0, 2 * np.pi, 72)
    pts = np.stack([cx + r * np.cos(th), cy + r * np.sin(th)], 1)
    pts[:, 0] = np.clip(pts[:, 0], x0, x1); pts[:, 1] = np.clip(pts[:, 1], 0, 8)
    return pts


def glass(base, box, r=22, alpha=170):
    x0, y0, x1, y1 = [int(v) for v in box]
    reg = base.crop((x0, y0, x1, y1)).filter(ImageFilter.GaussianBlur(14))
    m = Image.new('L', reg.size, 0); ImageDraw.Draw(m).rounded_rectangle((0, 0, *reg.size), r, fill=255)
    base.paste(reg, (x0, y0), m)
    ov = Image.new('RGBA', base.size); ImageDraw.Draw(ov).rounded_rectangle(box, r, fill=(12, 16, 26, alpha), outline=(255, 255, 255, 40), width=2)
    base.alpha_composite(ov)


def render(P, fr, card_touch=None):
    base = Image.open(os.path.join(P.FD, f'{fr}.jpg')).convert('RGBA')
    ov = Image.new('RGBA', (W * K, H * K)); d = ImageDraw.Draw(ov, 'RGBA'); f2 = P.V2.get(fr)
    xy = {p: P.xy(fr, p) for p in TEAM}
    # ---------------- on the sand: coverage clipped to each player's own half, uncovered cells
    for half, (x0, x1) in enumerate(((0, 8), (8, 16))):
        pl = [p for p in TEAM if xy[p] and (x0 <= xy[p][0] < x1 or (half == 0 and xy[p][0] < 0) or (half == 1 and xy[p][0] > 16))]
        if not pl: continue
        cells = P.cells[(P.cells[:, 0] >= x0) & (P.cells[:, 0] < x1)]
        dist = np.min(np.stack([np.hypot(cells[:, 0] - xy[p][0], cells[:, 1] - xy[p][1]) for p in pl]), 0)
        for cx, cy in cells[dist > P.reach]:
            q = P2([[cx - .125, cy - .125, 0], [cx + .125, cy - .125, 0], [cx + .125, cy + .125, 0], [cx - .125, cy + .125, 0]])
            d.polygon([tuple(v) for v in q], fill=(230, 40, 50, 42))
        for p in pl:
            poly = clip_disc(*xy[p], P.reach, x0, x1); q = P2(np.c_[poly, np.zeros(len(poly))])
            d.polygon([tuple(v) for v in q], fill=COL[TEAM[p]] + (30,), outline=COL[TEAM[p]] + (200,), width=3 * K // 2)
    # court square lines, faint
    for xx in (8 / 3, 16 / 3, 8 + 8 / 3, 8 + 16 / 3):
        d.line([tuple(v) for v in P2([[xx, 0, 0], [xx, 8, 0]])], fill=(255, 255, 255, 55), width=2 * K)
    for yy in (8 / 3, 16 / 3):
        d.line([tuple(v) for v in P2([[0, yy, 0], [16, yy, 0]])], fill=(255, 255, 255, 55), width=2 * K)
    # partner distance and distance to the net
    for team in ('ISR', 'BRA'):
        ps = [p for p in TEAM if TEAM[p] == team and xy[p]]
        if len(ps) == 2:
            q = P2([[*xy[ps[0]], 0], [*xy[ps[1]], 0]]); d.line([tuple(q[0]), tuple(q[1])], fill=COL[team] + (230,), width=4 * K)
            m = (q[0] + q[1]) / 2; dist = np.hypot(xy[ps[0]][0] - xy[ps[1]][0], xy[ps[0]][1] - xy[ps[1]][1])
            pill(d, m[0], m[1] + 8 * K, f'{dist:.1f} m apart', f(17 * K, True), INK, COL[team] + (235,), anchor='mt')
    for p in TEAM:
        if xy[p]:
            x, y = xy[p]; q = P2([[x, y, 0], [8, y, 0]])
            for k in range(12):   # dashed
                a = q[0] + (q[1] - q[0]) * k / 12; b = q[0] + (q[1] - q[0]) * (k + .55) / 12; d.line([tuple(a), tuple(b)], fill=(255, 255, 255, 150), width=2 * K)
            m = q[0] + (q[1] - q[0]) * .55
            pill(d, m[0], m[1] - 34 * K, f'{abs(8 - x):.1f} m to net', f(13 * K, True), INK, (255, 255, 255, 200), pad=5, anchor='mt')
    # ---------------- on the players: body-part rays, knee angles, trunk lean, tags
    sap = sapiens()
    for p in TEAM:
        c = COL[TEAM[p]]
        for part, pc, L in RAYS:
            g = P.bd.get((f2, p, part))
            if g is None: continue
            col = (pc or c) + (235,)
            for r_ in g.itertuples():
                o = np.array([r_.ox, r_.oy, r_.oz]); fv = np.array([r_.fx, r_.fy, 0])
                q = P2([o, o + fv * L]); arrow(d, q[0], q[1], col, (5 if part == 'shoulders' else 3.5) * K)
        if (fr, p) in sap.index:
            s = sap.loc[(fr, p)]
            ok = lambda j: s[f'{j}_s'] >= 0.35
            pt = lambda j: np.array([s[f'{j}_x'], s[f'{j}_y']]) * K
            for side in ('left', 'right'):
                h_, k_, a_ = f'{side}_hip', f'{side}_knee', f'{side}_ankle'
                if ok(h_) and ok(k_) and ok(a_):
                    A_, Bk, C_ = pt(h_), pt(k_), pt(a_); ang = angle(A_, Bk, C_)
                    a1 = np.degrees(np.arctan2(*(A_ - Bk)[::-1])); a2 = np.degrees(np.arctan2(*(C_ - Bk)[::-1]))
                    lo, hi = sorted([a1, a2]);
                    if hi - lo > 180: lo, hi = hi, lo + 360
                    rr_ = 16 * K; d.arc([Bk[0] - rr_, Bk[1] - rr_, Bk[0] + rr_, Bk[1] + rr_], lo, hi, fill=PINK + (255,), width=3 * K)
                    d.text((Bk[0] + (18 if side == 'left' else -62) * K, Bk[1] - 9 * K), f'{ang:.0f}°', font=f(14 * K, True), fill=PINK, stroke_width=2 * K, stroke_fill=(0, 0, 0))
            if all(ok(j) for j in ('left_shoulder', 'right_shoulder', 'left_hip', 'right_hip')):
                sh = (pt('left_shoulder') + pt('right_shoulder')) / 2; hp = (pt('left_hip') + pt('right_hip')) / 2
                lean = float(np.degrees(np.arctan2(abs(sh[0] - hp[0]), hp[1] - sh[1])))
                d.line([tuple(hp), tuple(sh)], fill=CYAN + (230,), width=3 * K); d.line([tuple(hp), (hp[0], sh[1])], fill=(255, 255, 255, 110), width=2 * K)
                d.text((sh[0] + 10 * K, (sh[1] + hp[1]) / 2 - 10 * K), f'lean {lean:.0f}°', font=f(13 * K, True), fill=CYAN, stroke_width=2 * K, stroke_fill=(0, 0, 0))
        if (fr, p) in P.box.index:
            b = P.box.loc[(fr, p)]; q = P.pos.loc[(fr, p)] if (fr, p) in P.pos.index else None
            sp = f'{q.speed:.1f} m/s' if q is not None and np.isfinite(q.speed) else '-'
            sq = str(q.square) if q is not None else ''
            w = pill(d, (b.x1 + b.x2) / 2 * K, b.y1 * K - 62 * K, f'{NAME[p]}', f(22 * K, True), INK, c + (240,), anchor='mt')
            pill(d, (b.x1 + b.x2) / 2 * K, b.y1 * K - 30 * K, f'{sp}  ·  {sq}', f(14 * K, True), WHITE, (10, 14, 22, 200), pad=5, anchor='mt')
            if q is not None and bool(q.airborne): pill(d, (b.x1 + b.x2) / 2 * K + w / 2 + 8 * K, b.y1 * K - 62 * K, 'AIR', f(14 * K, True), INK, GOLD + (240,), pad=5)
    # ---------------- ball
    pts = [P.bpx.loc[g, ['center_x', 'center_y']].values * K for g in range(fr - 16, fr + 1) if g in P.bpx.index]
    for k in range(1, len(pts)): d.line([tuple(pts[k - 1]), tuple(pts[k])], fill=(255, 240, 200, 40 + 13 * k), width=int((2 + k * .35) * K))
    if fr in P.bpx.index:
        bx, by = P.bpx.loc[fr, ['center_x', 'center_y']].values * K
        d.ellipse([bx - 24 * K, by - 24 * K, bx + 24 * K, by + 24 * K], outline=(255, 255, 255, 255), width=3 * K)
        if f2 in P.bh.index and np.isfinite(P.bh.at[f2, 'height_m']):
            q = P.bh.loc[f2]; gp = P2([[q.court_x_m, q.court_y_m, 0]])[0]
            d.line([(bx, by + 24 * K), tuple(gp)], fill=(255, 255, 255, 150), width=2 * K)
            d.ellipse([gp[0] - 12 * K, gp[1] - 6 * K, gp[0] + 12 * K, gp[1] + 6 * K], fill=(0, 0, 0, 130), outline=(255, 255, 255, 160), width=K)
            sp = P.bspeed.get(fr)
            pill(d, bx + 30 * K, by - 30 * K, f'{q.height_m:.1f} m' + (f'  ·  {sp:.1f} m/s' if sp else ''), f(17 * K, True), INK, (255, 255, 255, 230), pad=6)
    if P.LAND and P.LAND_F and fr >= P.LAND_F:
        L = P2([[*P.LAND, 0]])[0]
        for s_ in (1, -1): d.line([(L[0] - 28 * K, L[1] - 14 * K * s_), (L[0] + 28 * K, L[1] + 14 * K * s_)], fill=RED + (255,), width=7 * K)
        pill(d, L[0], L[1] + 22 * K, f'lands  {P.pe.square}', f(18 * K, True), WHITE, RED + (240,), anchor='mt')
    base.alpha_composite(ov.resize((W, H), Image.LANCZOS))
    # ---------------- HUD (glass panels)
    glass(base, (14, 12, 610, 182), alpha=225); d = ImageDraw.Draw(base, 'RGBA')
    d.text((46, 32), f'POINT {P.R}', font=f(40, True), fill=WHITE); d.text((300, 46), f'SET {P.set}  ·  score on court', font=f(16, True), fill=DIM)
    x = 46
    for txt, c in (('ISR', ISR), (f' {P.before[0]} - {P.before[1]} ', WHITE), ('BRA', BRA)):
        d.text((x, 88), txt, font=f(30, True), fill=c); x += d.textlength(txt, font=f(30, True))
    if fr >= P.END: d.text((x + 14, 88), f'->  {P.after[0]} - {P.after[1]}', font=f(30, True), fill=GREEN)
    d.text((46, 136), f'{(fr - P.A) / 25:4.1f} s  ·  touch {int((P.T.frame <= fr).sum())} of {len(P.T)}', font=f(18, True), fill=DIM)
    glass(base, (1500, 22, 1896, 166))
    d = ImageDraw.Draw(base, 'RGBA'); y = 34
    for lab, c in (('eyes', WHITE), ('shoulders  (team colour)', ISR), ('knees', ORANGE), ('feet', GREEN)):
        d.line([(1520, y + 10), (1570, y + 10)], fill=c, width=4); d.text((1582, y), lab, font=f(15, True), fill=WHITE); y += 22
    d.text((1520, y + 2), 'arcs = knee angle  ·  cyan = trunk lean', font=f(13), fill=PINK); d.text((1520, y + 20), f'zone = reach in {REACH_T}s  ·  red = uncovered', font=f(13), fill=DIM)
    # touch chips
    glass(base, (24, 980, 1896, 1060), r=18)
    d = ImageDraw.Draw(base, 'RGBA'); x = 40
    for i, t in enumerate(P.T.itertuples()):
        done = t.frame <= fr; now = abs(t.frame - fr) <= 8; c = COL[TEAM[t.player]]
        s_ = f"{NAME[t.player]} · {t.body_part} · {t.action}"; w = d.textlength(s_, font=f(15, True)) + 22
        if x + w > 1880: break
        d.rounded_rectangle((x, 996, x + w, 1044), 12, fill=(c + (255,)) if now else ((c + (150,)) if done else (60, 68, 86, 160)), outline=(255, 255, 255, 230) if now else None, width=3)
        d.text((x + 11, 1010), s_, font=f(15, True), fill=INK if done or now else (150, 158, 176)); x += w + 10
    if card_touch is not None: touch_card(base, P, card_touch, fr)
    if fr >= P.END and card_touch is None:
        glass(base, (560, 880, 1360, 960), r=20); d = ImageDraw.Draw(base, 'RGBA')
        msg = f"{NAME[P.LAST.player]}'s {P.LAST.body_part} {P.LAST.action}  ->  point {'Israel' if P.WIN == 'ISR' else 'Brazil'}"
        w = d.textlength(msg, font=f(30, True)); d.text((960 - w / 2, 900), msg, font=f(30, True), fill=GOLD)
    return base.convert('RGB')


def touch_card(base, P, t, fr):
    tb = P.TB.loc[t.touch] if t.touch in P.TB.index else None; ts = P.TS.loc[t.touch] if t.touch in P.TS.index else None
    to = P.TO.loc[t.touch] if t.touch in P.TO.index else None; c = COL[TEAM[t.player]]
    bx = P.box.loc[(fr, t.player)] if (fr, t.player) in P.box.index else None
    w = 420; y0 = 196
    x0 = 24 if (bx is not None and (bx.x1 + bx.x2) / 2 > 960) else W - 24 - w
    part = (t.body_part or '?') + (f' {t.limb_side}' if isinstance(t.limb_side, str) else '')
    sval = lambda v: v if isinstance(v, str) else None
    arr = (sval(tb.stance_label) or sval(tb.stance) or '-') if tb is not None else '-'
    arr = {'set': 'standing still', 'moving': 'on the move', 'jump': 'in the air', 'air': 'in the air', 'one_foot': 'on one foot'}.get(arr, arr)
    nx = P.nxt.get(int(t.frame)); xy = P.xy(int(t.frame), t.player)
    fmt = lambda v, u='', nd=1: (f'{float(v):.{nd}f}{u}' if v is not None and np.isfinite(float(v)) else '-') if not isinstance(v, str) else v
    rows = [('result', str(to.quality).replace('_', ' ') if to is not None else '-'), ('ball height', fmt(t.ball_height_m, ' m', 2)),
            ('ball speed', fmt(P.bspeed.get(int(t.frame)), ' m/s')), ('player speed before', fmt(ts.approach_speed if ts is not None else None, ' m/s')),
            ('arrived', arr), ('knees  L / R', f"{fmt(tb.knee_l, '°', 0)} / {fmt(tb.knee_r, '°', 0)}" if tb is not None else '-'),
            ('hips  L / R', f"{fmt(tb.hip_l, '°', 0)} / {fmt(tb.hip_r, '°', 0)}" if tb is not None else '-'),
            ('trunk lean', f"{fmt(tb.trunk_lean, '°', 0)} {sval(tb.trunk_lean_dir) or ''}" if tb is not None else '-'),
            ('to the net', fmt(abs(8 - xy[0]) if xy else None, ' m')), ('partner', fmt(P.form.loc[(P.V2[int(t.frame)], TEAM[t.player])].distance if (P.V2[int(t.frame)], TEAM[t.player]) in P.form.index else None, ' m apart'))]
    if t.body_part == 'chest' and t.touch in P.CS.index:
        rows.append(('feet apart (chest)', fmt(P.CS.loc[t.touch].stance, ' m', 2)))
    if nx: rows.append(('ball in the air until next touch', f'{(nx - t.frame) / 25:.2f} s'))
    if t.touch in P.SQ.index and t.action == 'set':
        q = P.SQ.loc[t.touch]; rows += [('set apex', fmt(q.apex_m, ' m')), ('partner moved', fmt(q.partner_move_m, ' m'))]
    h = 116 + 40 * min(len(rows), 15) + 50
    glass(base, (x0, y0, x0 + w, y0 + h), r=26, alpha=195); d = ImageDraw.Draw(base, 'RGBA')
    d.rounded_rectangle((x0, y0, x0 + w, y0 + 92), 26, fill=c + (255,)); d.rectangle((x0, y0 + 60, x0 + w, y0 + 92), fill=c + (255,))
    d.text((x0 + 24, y0 + 12), NAME[t.player].upper(), font=f(40, True), fill=INK)
    d.text((x0 + 24, y0 + 60), f'{part}  ·  {t.action}', font=f(22, True), fill=INK)
    y = y0 + 116
    for lab, val in rows[:15]:
        d.text((x0 + 22, y), lab, font=f(15), fill=DIM); vw = d.textlength(str(val), font=f(20, True)); d.text((x0 + w - 22 - vw, y - 3), str(val), font=f(20, True), fill=WHITE)
        d.line([(x0 + 26, y + 30), (x0 + w - 26, y + 30)], fill=(255, 255, 255, 30)); y += 40
    k = list(P.T.touch).index(t.touch) + 1
    d.text((x0 + 22, y0 + h - 38), f'touch {k} of {len(P.T)}  ·  frame {int(t.frame)}', font=f(14), fill=DIM)


def title_card(lines, sub=(), bg_frame=None):
    base = (Image.open(bg_frame).convert('RGBA').filter(ImageFilter.GaussianBlur(10)) if bg_frame else Image.new('RGBA', (W, H), (12, 16, 24, 255)))
    ov = Image.new('RGBA', (W, H), (8, 10, 16, 175)); base.alpha_composite(ov); d = ImageDraw.Draw(base)
    y = 360 - 30 * len(sub)
    for txt, size, col in lines:
        fo = f(size, True); w = d.textlength(txt, font=fo); d.text(((W - w) / 2, y), txt, font=fo, fill=col); y += size + 26
    for s_ in sub:
        fo = f(26); w = d.textlength(s_, font=fo); d.text(((W - w) / 2, y + 16), s_, font=fo, fill=DIM); y += 44
    return base.convert('RGB')


def build(out, rallies):
    pts = [Point(R) for R in rallies]
    ff = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', '25', '-i', '-',
                           '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '18', '-preset', 'slow', '-movflags', '+faststart', out], stdin=subprocess.PIPE)
    put = lambda im, n: [ff.stdin.write(im.tobytes()) for _ in range(n)]
    def fade(a, b, n=12):
        for i in range(n): put(Image.blend(a, b, (i + 1) / n), 1)
    first = os.path.join(pts[0].FD, f'{pts[0].A}.jpg')
    intro = title_card([('ISRAEL  vs  BRAZIL', 72, WHITE), ('EFVL World Challenge Graz 2022  ·  final', 30, GOLD)],
                       [f"Points {' and '.join(str(p.R) for p in pts)}, with every measurement drawn on the court and on the players"], first)
    put(intro, 100); prev = intro
    for P in pts:
        t1 = title_card([(f'POINT {P.R}', 96, WHITE), (f"set {P.set}  ·  ISR {P.before[0]} - {P.before[1]} BRA  ·  {len(P.T)} touches", 32, GOLD)],
                        ['half speed  ·  slow motion and a data card at every touch'], os.path.join(P.FD, f'{P.A}.jpg'))
        fade(prev, t1); put(t1, 70)
        f0 = render(P, P.A); fade(t1, f0)
        tf = set(int(x) for x in P.T.frame)
        for fr in range(P.A, P.B + 1):
            near = min((abs(fr - x) for x in tf), default=99)
            card = None
            for t in P.T.itertuples():
                if 0 <= fr - t.frame <= 22: card = t
            im = render(P, fr, card)
            put(im, 5 if near <= 4 else 2)
            if fr in tf: put(im, 30)                       # hold on the touch with its card
            if fr == P.END: put(im, 25)
            if fr % 40 == 0: print(P.R, fr, flush=True)
        prev = im
        if P.LAND_F and P.LAND_F > P.B:
            pass
        end = title_card([(f"POINT {'ISRAEL' if P.WIN == 'ISR' else 'BRAZIL'}", 84, ISR if P.WIN == 'ISR' else BRA),
                          (f"{NAME[P.LAST.player]}'s {P.LAST.body_part} {P.LAST.action}" + (f"  ·  lands in {P.pe.square}" if isinstance(P.pe.square, str) else ''), 34, WHITE),
                          (f"ISR {P.after[0]} - {P.after[1]} BRA", 40, GOLD)], [], os.path.join(P.FD, f'{P.B}.jpg'))
        fade(prev, end); put(end, 90); prev = end
    outro = title_card([('Footvolley analysis', 60, WHITE), ('positions · coverage · distances · body direction · joint angles · ball flight', 26, GOLD)],
                       ['data: player tracking, Sapiens2 pose, ball 3-D fit, owner-verified touches and point endings'], first)
    fade(prev, outro); put(outro, 100)
    ff.stdin.close(); ff.wait(); print('wrote', out)


if __name__ == '__main__':
    if '--preview' in sys.argv:
        k = sys.argv.index('--preview'); R = int(sys.argv[k + 1]); P = Point(R)
        for fr in map(int, sys.argv[k + 2:]):
            card = None
            for t in P.T.itertuples():
                if 0 <= fr - t.frame <= 22: card = t
            render(P, fr, card).save(os.path.join(S, f'show_{R}_{fr}.jpg'), quality=88)
    else:
        build(sys.argv[1], [int(x) for x in sys.argv[2:]])
