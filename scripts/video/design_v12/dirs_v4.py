"""Face and knee directions computed again, straight from the Sapiens2 pose of the analysed video (v3 frames, no
frame mapping), with the front/back of each body part fixed by anatomy instead of by the pose's left/right labels.

  feet      heel -> big toe on the sand (needs no left/right label): the most reliable "forward" a player has.
  knees     perpendicular to the line between the knees, at knee height. Its front/back is taken from the feet
            (knees point over the toes). Where the knee line can't say much (knees one behind the other, or the
            perpendicular more than 70 deg off the feet, as in a lunge), the feet direction is used.
  shoulders perpendicular to the shoulder line; front/back from the knees (the trunk can't be turned more than
            90 deg from the legs). Only used to check the face.
  face      from the midpoint of the ears to the nose, at eye height. It is flipped (a front/back mix-up of the pose)
            only when it points more than 110 deg from the shoulders AND more than 100 deg away from the ball, which
            footvolley players nearly always watch; with no ball position, only past 135 deg from the shoulders.
Directions are smoothed with a circular mean over 5 frames, and gaps of up to 4 frames are bridged.
"""
import os, json
import numpy as np, pandas as pd
import point_show as ps

cam = ps.cam
STAT = {k: v['stature_m'] for k, v in json.load(open('data/analysis/player_statures.json')).items()}
CODE = ps.CODE
J = ['nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear', 'left_shoulder', 'right_shoulder', 'left_hip', 'right_hip',
     'left_knee', 'right_knee', 'left_ankle', 'right_ankle', 'left_heel', 'right_heel', 'left_big_toe', 'right_big_toe']
_CACHE = {}


def on_plane(uv, z):
    d = cam.ray(np.asarray(uv, float).reshape(-1, 2)); return cam.C + ((-z - cam.C[2]) / d[:, 2])[:, None] * d


def up(P):
    P = np.array(P, float); P[:, 2] = -P[:, 2]; return P                                      # camera z (down) -> height


def unit(v):
    n = np.linalg.norm(v); return v / n if n > 1e-9 else None


def ang(a, b):
    return float(np.degrees(np.arccos(np.clip(a @ b, -1, 1))))


def frame_dirs(r, st):
    g = lambda j: np.array([r[f'{j}_x'], r[f'{j}_y']]); ok = lambda j: r[f'{j}_s'] >= 0.35
    out = {}
    feet = []
    for s in ('left', 'right'):
        if ok(f'{s}_heel') and ok(f'{s}_big_toe'):
            P = on_plane([g(f'{s}_heel'), g(f'{s}_big_toe')], 0.03); v = (P[1] - P[0])[:2]; L = np.linalg.norm(v)
            if 0.08 <= L <= 0.40: feet.append(v / L); out['foot_' + s[0]] = (v / L, up(P), 'ok')
    fd = unit(np.mean(feet, 0)) if feet else None
    if fd is not None: out['feet'] = fd

    def perp(a, b, z, span):
        if not (ok(a) and ok(b)): return None, None
        P = on_plane([g(b), g(a)], z); rv = (P[0] - P[1])[:2]; w = np.linalg.norm(rv)        # right - left
        if not (span[0] <= w <= span[1]): return None, P
        rv /= w; return np.array([rv[1], -rv[0]]), P                                          # forward by the labels
    kf, KP = perp('left_knee', 'right_knee', 0.28 * st, (0.10, 0.70))
    if KP is None and not (ok('left_knee') and ok('right_knee')): KP = None
    kv, how = None, None
    if kf is not None and fd is not None:
        if kf @ fd < 0: kf = -kf                                                              # front/back from the feet
        kv, how = (kf, 'knees') if ang(kf, fd) <= 70 else (fd, 'feet')
    elif fd is not None: kv, how = fd, 'feet'
    elif kf is not None: kv, how = kf, 'labels'
    if kv is not None and (ok('left_knee') and ok('right_knee')):
        out['knees'] = (kv, up(on_plane([g('left_knee'), g('right_knee')], 0.28 * st)), how)
    sf, SP = perp('left_shoulder', 'right_shoulder', 0.82 * st, (0.22, 0.60))
    if sf is not None and kv is not None and sf @ kv < 0: sf = -sf
    if sf is not None: out['shoulders'] = sf; out['chest'] = (sf, up(SP), 'ok')
    z = 0.93 * st
    if ok('nose') and (ok('left_ear') or ok('right_ear') or (ok('left_eye') and ok('right_eye'))):
        ears = [g(e) for e in ('left_ear', 'right_ear') if ok(e)]
        B = on_plane(ears if ears else [g('left_eye'), g('right_eye')], z).mean(0); N = on_plane([g('nose')], z)[0]
        v = (N - B)[:2]; L = np.linalg.norm(v)
        if 0.02 <= L <= 0.35:
            v = v / L
            eyes = [g(e) for e in ('left_eye', 'right_eye') if ok(e)] or [g('nose')]
            out['eyes'] = (v, up(on_plane(eyes, z)), 'raw')
    return out


def build(A, B):
    key = (A, B)
    if key in _CACHE: return _CACHE[key]
    cols = ['frame', 'player'] + [f'{j}_{c}' for j in J for c in 'xys']
    it = pd.read_csv('data/pose/sapiens2/sapiens2_pose_v3_00000-13494.csv', usecols=cols, chunksize=50000)
    d = pd.concat(c[c.frame.between(A - 4, B + 4)] for c in it); d['player'] = d.player.map(lambda s: CODE.get(s, s))
    d = d.drop_duplicates(['frame', 'player'])
    raw = {}
    for _, r in d.iterrows():
        if r.player in STAT: raw[(int(r.frame), r.player)] = frame_dirs(r, STAT[r.player])
    _CACHE[key] = raw; return raw


def face_sign(P, PL, fr, x):
    """+1 keeps the ears->nose direction, -1 flips it: only when it points against BOTH the shoulders and the ball"""
    v = x['eyes'][0]; sh = x.get('shoulders'); against_body = sh is not None and ang(v, sh) > 110
    f2 = P.V2.get(fr); xy = P.xy(fr, PL); bdir = None
    if xy and f2 in P.bh.index and np.isfinite(P.bh.at[f2, 'court_x_m']):
        bdir = unit(np.array([P.bh.at[f2, 'court_x_m'] - xy[0], P.bh.at[f2, 'court_y_m'] - xy[1]]))
    if bdir is not None and np.hypot(*(np.array([P.bh.at[f2, 'court_x_m'], P.bh.at[f2, 'court_y_m']]) - xy)) < 0.6: bdir = None   # ball right above him
    if bdir is None: return (-1, 'flipped') if (sh is not None and ang(v, sh) > 135) else (1, 'ok')
    away_ball = ang(v, bdir) > 100
    if against_body and away_ball: return -1, 'flipped'
    return 1, 'ok'


def seg(P, PL, fr, part, span=2):
    """same shape as dir_duo.seg: dict(o=[3D origins], v=unit 3-vector, ang=deg from the net); None if not known"""
    raw = build(P.A, P.B)
    cur = raw.get((fr, PL), {})
    vs = []; how = None
    for g_ in range(fr - span, fr + span + 1):
        xx = raw.get((g_, PL), {}); x = xx.get(part)
        if x is None: continue
        if part == 'eyes':
            sg, h = face_sign(P, PL, g_, xx); vs.append(sg * x[0])
            if g_ == fr: how = h
        else: vs.append(x[0])
    o = cur.get(part)
    if o is None:                                                     # bridge short gaps with the nearest frame
        for dd_ in (1, -1, 2, -2, 3, -3, 4, -4):
            o = raw.get((fr + dd_, PL), {}).get(part)
            if o is not None: break
    if o is None or not vs: return None
    v = unit(np.mean(vs, 0))
    if v is None: return None
    xy = P.xy(fr, PL); left = (xy[0] < 8) if xy else (np.mean(o[1][:, 0]) < 8)
    net = np.array([1., 0.]) if left else np.array([-1., 0.])
    return dict(o=list(o[1]), v=np.array([v[0], v[1], 0.]), ang=ang(v, net), how=how or o[2])
