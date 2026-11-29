"""Metrics the full match report needs that the pipeline did not have yet. Writes data/analysis/report/:
  touch_directions.csv  head / chest / knees / feet direction (degrees from straight at the net) at every touch,
                        with the method of scripts/video/design_v12/dirs_v4.py (Sapiens2 pose, front/back by anatomy)
  set_partner.csv       at every set: where the partner stands (distance, nearer the net or deeper, how far to the side)
                        and how far his chest is turned from the setter
  set_foot_side.csv     foot sets: where the kicking ankle is across the body in the picture (left / centre / right of
                        the hips). Image-plane estimate; rows with hips narrower than 12 px are marked unreliable.
usage: python scripts/report/report_metrics.py"""
import os, sys
import numpy as np, pandas as pd
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')); os.chdir(ROOT)
sys.path.insert(0, 'scripts/video/design_v12')
import dirs_v4 as dv
OUT = 'data/analysis/report'; os.makedirs(OUT, exist_ok=True)
T = pd.read_csv('data/analysis/touch_outcomes.csv'); T = T[T.player.notna()].copy(); T['frame'] = T.frame.astype(int)
pos = pd.read_csv('data/analysis/player_positions_v3.csv', usecols=['frame', 'player', 'x', 'y']).drop_duplicates(['frame', 'player']).set_index(['frame', 'player'])
fm = pd.read_csv('data/mappings/frame_mapping_v3.csv'); fm = fm[~fm.deleted]
need = set(int(f) + d for f in T.frame for d in range(-2, 3))
cols = ['frame', 'player'] + [f'{j}_{c}' for j in dv.J for c in 'xys']
sap = pd.concat(c[c.frame.isin(need)] for c in pd.read_csv('data/pose/sapiens2/sapiens2_pose_v3_00000-13494.csv', usecols=cols, chunksize=50000))
sap['player'] = sap.player.map(lambda s: dv.CODE.get(s, s)); sap = sap.drop_duplicates(['frame', 'player'])


class Match:
    A, B = 0, int(T.frame.max()) + 5; V2 = dict(zip(fm.v3_frame, fm.v2_frame)); bh = pd.read_csv('data/analysis/ball_height_v2.csv').set_index('frame')
    def xy(self, fr, p):
        if (fr, p) in pos.index:
            q = pos.loc[(fr, p)]
            if np.isfinite(q.x): return float(q.x), float(q.y)
        return None


P = Match(); raw = {}
for _, r in sap.iterrows():
    if r.player in dv.STAT: raw[(int(r.frame), r.player)] = dv.frame_dirs(r, dv.STAT[r.player])
dv._CACHE[(P.A, P.B)] = raw
TEAM = dict(zip(T.player, T.team)); MATE = {p: [q for q in TEAM if TEAM[q] == TEAM[p] and q != p][0] for p in TEAM}
rows = []
for t in T.itertuples():
    d = dict(touch=t.touch, frame=t.frame, rally=t.rally, player=t.player, team=t.team, action=t.action, body_part=t.body_part, success=t.success)
    for part, name in (('eyes', 'head'), ('chest', 'chest'), ('knees', 'knees')):
        s = dv.seg(P, t.player, t.frame, part); d[name] = round(s['ang'], 1) if s else np.nan
    ft = [s['ang'] for s in (dv.seg(P, t.player, t.frame, 'foot_l'), dv.seg(P, t.player, t.frame, 'foot_r')) if s]; d['feet'] = round(float(np.mean(ft)), 1) if ft else np.nan
    v = [d[k] for k in ('head', 'chest', 'knees', 'feet') if np.isfinite(d[k])]; d['twist'] = round(max(v) - min(v), 1) if len(v) >= 2 else np.nan
    rows.append(d)
D = pd.DataFrame(rows); D.to_csv(f'{OUT}/touch_directions.csv', index=False)
rows = []
for t in T[T.action == 'set'].itertuples():
    a, b = P.xy(t.frame, t.player), P.xy(t.frame, MATE[t.player])
    if not (a and b): continue
    left = a[0] < 8; net = 1 if left else -1; dn = (abs(8 - a[0]) - abs(8 - b[0]))            # + = partner nearer the net than the setter
    c = dv.seg(P, MATE[t.player], t.frame, 'chest'); to_setter = np.array([a[0] - b[0], a[1] - b[1]]); to_setter = to_setter / (np.linalg.norm(to_setter) or 1)
    rows.append(dict(touch=t.touch, rally=t.rally, setter=t.player, partner=MATE[t.player], team=t.team, body_part=t.body_part, success=t.success, quality=t.quality,
                     distance_m=round(float(np.hypot(a[0] - b[0], a[1] - b[1])), 2), partner_nearer_net_m=round(dn, 2), partner_side_m=round(abs(a[1] - b[1]), 2),
                     partner_net_dist_m=round(abs(8 - b[0]), 2), partner_chest_from_net=round(c['ang'], 1) if c else np.nan,
                     partner_chest_from_setter=round(dv.ang(c['v'][:2], to_setter), 1) if c else np.nan))
pd.DataFrame(rows).to_csv(f'{OUT}/set_partner.csv', index=False)
S = sap.set_index(['frame', 'player']); rows = []
for t in T[(T.action == 'set') & (T.body_part == 'foot') & T.limb_side.isin(['left', 'right'])].itertuples():
    if (t.frame, t.player) not in S.index: continue
    r = S.loc[(t.frame, t.player)]; g = lambda j: np.array([r[f'{j}_x'], r[f'{j}_y']])
    hl, hr, an = g('left_hip'), g('right_hip'), g(f'{t.limb_side}_ankle'); w = np.linalg.norm(hr - hl); ok = w >= 12 and min(r.left_hip_s, r.right_hip_s, r[f'{t.limb_side}_ankle_s']) >= 0.35
    u = float((an - (hl + hr) / 2) @ (hr - hl) / (w * w)) if w > 0 else np.nan                 # -0.5 = at the left hip, +0.5 = at the right hip
    own = u if t.limb_side == 'right' else -u                                                    # + = towards the kicking foot's own side
    where = 'outside own hip' if own > 0.75 else 'under own hip' if own > 0.25 else 'centre of body' if own > -0.25 else 'across the body'
    rows.append(dict(touch=t.touch, rally=t.rally, player=t.player, foot=t.limb_side, across_hips=round(u, 2), own_side=round(own, 2), where=where, hip_px=round(float(w), 1), reliable=bool(ok), success=t.success, quality=t.quality))
pd.DataFrame(rows).to_csv(f'{OUT}/set_foot_side.csv', index=False)
print(D.groupby(['player', 'action'])[['head', 'chest', 'knees', 'feet', 'twist']].median().round(0).to_string()); print(D[['head', 'chest', 'knees', 'feet']].notna().mean().round(2).to_dict())
