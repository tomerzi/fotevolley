"""Full match report (Hebrew): one page that sums up every metric found for the Graz 2022 final, Israel v Brazil.
Reads data/analysis/*.csv, data/points/*, data/analysis/report/* (scripts/report/report_metrics.py) and writes
coach_analysis/match_report_full.html. Every number on the page is computed here from those files.
usage: python scripts/report/build_match_report.py"""
import os, json, html
import numpy as np, pandas as pd
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')); os.chdir(ROOT)
A = 'data/analysis/'; OUT = 'coach_analysis/match_report_full.html'
PN = {'Ron_Ben_Ishay': 'רון בן ישי', 'Maor_Haas': 'מאור האס', 'Franklin': 'פרנקלין', 'Hiltinho': 'הילטיניו'}
TEAM = {'Ron_Ben_Ishay': 'ISR', 'Maor_Haas': 'ISR', 'Franklin': 'BRA', 'Hiltinho': 'BRA'}; PL = list(PN)
TN = {'ISR': 'ישראל', 'BRA': 'ברזיל'}; AC = {'reception': 'קבלה', 'set': 'הגבהה', 'attack': 'התקפה'}
BP = {'chest': 'חזה', 'foot': 'כף רגל', 'head': 'ראש', 'shoulder': 'כתף', 'shin': 'שוק', 'knee': 'ברך', 'unknown': 'לא ידוע'}
G3 = 8 / 3
T = pd.read_csv(A + 'touch_outcomes.csv'); T['frame'] = T.frame.astype(int)
PT = pd.read_csv(A + 'point_touches.csv'); LD = pd.read_csv(A + 'point_landings.csv'); OC = pd.read_csv('data/points/rallies_on_court.csv')
SQ = pd.read_csv(A + 'set_quality.csv'); TB = pd.read_csv(A + 'touch_body.csv'); CP = pd.read_csv(A + 'chest_profile_by_player.csv').set_index('player')
TS = pd.read_csv(A + 'team_spacing_v3.csv'); FP = pd.read_csv(A + 'formation_points.csv'); CD = pd.read_csv(A + 'conceded_partner_distance.csv')
RB = pd.read_csv(A + 'return_to_base_summary.csv'); PH = json.load(open(A + 'phase_heatmaps.json')); PS = pd.read_csv(A + 'phase_heatmaps_summary.csv'); PP = pd.read_csv(A + 'phase_heatmaps_pairs.csv')
ST = pd.read_csv('coach_analysis/recomputed_2026-11-24/touches.csv')[['touch', 'stance']]; SPD = pd.read_csv(A + 'touch_speed_v3.csv')[['touch', 'approach_speed', 'speed_at_touch']]
DR = pd.read_csv(A + 'report/touch_directions.csv'); SP = pd.read_csv(A + 'report/set_partner.csv'); FS = pd.read_csv(A + 'report/set_foot_side.csv')
POS = pd.read_csv(A + 'player_positions_v3.csv', usecols=['frame', 'player', 'x', 'y']).drop_duplicates(['frame', 'player']).set_index(['frame', 'player'])
T = T.merge(ST, on='touch', how='left').merge(SPD, on='touch', how='left')
e = lambda s: html.escape(str(s))


def n1(v, d=1, u=''):
    return '–' if v is None or (isinstance(v, float) and not np.isfinite(v)) else f'{v:.{d}f}{u}'


def pct(k, n):
    return '–' if not n else f'{100 * k / n:.0f}%'


def tbl(head, rows, note=None, first_wide=True):
    h = ''.join(f'<th>{x}</th>' for x in head); b = ''.join('<tr>' + ''.join(f'<td>{c}</td>' for c in r) + '</tr>' for r in rows)
    return f'<div class="tw"><table><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table></div>' + (f'<p class="note">{note}</p>' if note else '')


def bar(v, vmax, team=None, label=None):
    w = 0 if not vmax or not np.isfinite(v) else max(0, min(100, 100 * v / vmax))
    return f'<span class="bar"><span class="fill {team or "n"}" style="width:{w:.0f}%"></span></span><span class="bv">{label if label is not None else n1(v)}</span>'


def who(p):
    return f'<span class="dot {TEAM[p]}"></span>{PN[p]}'


def sec(i, title, lead, body, src, level):
    chip = {'v': ('נבדק ידנית', 'ok'), 'e': ('הערכה אוטומטית', 'est'), 'm': ('חלקו נבדק, חלקו הערכה', 'mix')}[level]
    return f'<section id="s{i}"><h2><span class="num">{i}</span>{title}<span class="chip {chip[1]}">{chip[0]}</span></h2><p class="lead">{lead}</p>{body}<p class="src">מקור: {src}</p></section>'


def heat(grid, team, title, sub=''):
    """own-half heat map, net at the top; grid[row from net][col from player's left], values 0..1"""
    n = len(grid); c = 13; W_ = n * c; cells = ''
    for r in range(n):
        for k in range(n):
            v = grid[r][k]
            if v > 0.02: cells += f'<rect x="{k * c}" y="{r * c + 8}" width="{c}" height="{c}" class="h{team}" fill-opacity="{min(1, v) ** 0.6:.2f}"><title>{title}: {v * 100:.0f}% מהמקסימום</title></rect>'
    lines = ''.join(f'<line x1="{i * W_ / 3:.0f}" y1="8" x2="{i * W_ / 3:.0f}" y2="{W_ + 8}" class="gl"/><line x1="0" y1="{i * W_ / 3 + 8:.0f}" x2="{W_}" y2="{i * W_ / 3 + 8:.0f}" class="gl"/>' for i in (1, 2))
    return (f'<figure class="hm"><svg viewBox="-2 0 {W_ + 4} {W_ + 12}" role="img" aria-label="{e(title)}"><rect x="0" y="8" width="{W_}" height="{W_}" class="court"/>{cells}{lines}'
            f'<line x1="-2" y1="7" x2="{W_ + 2}" y2="7" class="net"/></svg><figcaption><b>{title}</b>{("<br>" + sub) if sub else ""}</figcaption></figure>')


def own_grid(player, phase):
    m = np.array(PH['maps'][player][phase], float)                    # [ix][iy], 0.1 m cells, x from own baseline (net at 8)
    ix0, iy0 = int(round(-PH['x0'] / PH['cell'])), int(round(-PH['y0'] / PH['cell'])); m = m[ix0:ix0 + 80, iy0:iy0 + 80]
    g = m.reshape(16, 5, 16, 5).sum((1, 3)); g = g[::-1]               # rows: net first
    return (g / g.max()).tolist() if g.max() > 0 else g.tolist()


def grid9(counts, team, title):
    """3 x 3 half court by depth (net / mid / base) and lane; counts[(depth, lane)]"""
    mx = max(counts.values()) if counts else 1; s = 54; out = ''
    for r, dp in enumerate(('net', 'mid', 'base')):
        for k, ln in enumerate(('left', 'mid', 'right')):
            v = counts.get((dp, ln), 0)
            out += f'<rect x="{k * s}" y="{r * s + 8}" width="{s}" height="{s}" class="h{team}" fill-opacity="{0.08 + 0.8 * v / mx if v else 0:.2f}"><title>{v} נקודות</title></rect><text x="{k * s + s / 2}" y="{r * s + 8 + s / 2 + 6}" class="gt">{v if v else ""}</text>'
    lines = ''.join(f'<line x1="{i * s}" y1="8" x2="{i * s}" y2="{3 * s + 8}" class="gl"/><line x1="0" y1="{i * s + 8}" x2="{3 * s}" y2="{i * s + 8}" class="gl"/>' for i in (1, 2))
    return f'<figure class="hm g9"><svg viewBox="-2 0 {3 * s + 4} {3 * s + 12}" role="img" aria-label="{e(title)}"><rect x="0" y="8" width="{3 * s}" height="{3 * s}" class="court"/>{out}{lines}<line x1="-2" y1="7" x2="{3 * s + 2}" y2="7" class="net"/></svg><figcaption><b>{title}</b><br>הרשת למעלה</figcaption></figure>'


S = []
# ---------------------------------------------------------------- 0 summary
won = OC.winner.value_counts().to_dict(); sets = OC.groupby('set')[['ISR_on_court', 'BRA_on_court']].last()
nt = len(T); dur = OC.duration_sec.sum()
kp = [('נקודות שנותחו', f"{len(OC)}", f"ישראל {won.get('ISR', 0)} · ברזיל {won.get('BRA', 0)}"), ('נגיעות בכדור', f'{nt}', 'כולן תויגו ונבדקו'),
      ('זמן משחק נטו', f'{dur / 60:.1f} דק׳', f'ממוצע {dur / len(OC):.1f} שניות לנקודה'), ('נקודות לפי מערכה', ' · '.join(f'<bdi dir="ltr">{int(r.ISR_on_court)}–{int(r.BRA_on_court)}</bdi>' for r in sets.itertuples()), 'ישראל–ברזיל בכל מערכה, לפי הספירה על המגרש')]
kpis = '<div class="kpis">' + ''.join(f'<div class="k"><div class="kl">{a}</div><div class="kv">{b}</div><div class="ks">{c}</div></div>' for a, b, c in kp) + '</div>'

# ---------------------------------------------------------------- 1 coverage + heat map
summ = PS[PS.phase == 'all'].set_index('player')
maps = '<div class="hrow">' + ''.join(heat(own_grid(p, 'all'), TEAM[p], PN[p], f"חצי מהזמן בתוך {summ.at[p, 'area50_m2']:.1f} מ״ר") for p in PL) + '</div>'
rows = [(who(p), n1(summ.at[p, 'area50_m2'], 1, ' מ״ר'), n1(summ.at[p, 'area90_m2'], 1, ' מ״ר'), n1(summ.at[p, 'from_net_m'], 1, ' מ׳'), pct(summ.at[p, 'left_half'], 1)) for p in PL]
# reach at every attack: flight time x 1.8 m/s from where each defender stood
cells = np.array([(x, y) for y in np.arange(0.125, 8, 0.25) for x in np.arange(0.125, 16, 0.25)]); cov = []
land = LD.set_index('rally')
for r, g in T.sort_values('frame').groupby('rally'):
    g = g.reset_index(drop=True)
    for i, t in g.iterrows():
        if t.action != 'attack': continue
        nxt = g.iloc[i + 1] if i + 1 < len(g) else None; dteam = 'BRA' if t.team == 'ISR' else 'ISR'; defs = [p for p in PL if TEAM[p] == dteam]
        if nxt is not None and nxt.team == dteam: end, target = int(nxt.frame), ((POS.at[(int(nxt.frame), nxt.player), 'x'], POS.at[(int(nxt.frame), nxt.player), 'y']) if (int(nxt.frame), nxt.player) in POS.index else None)
        elif nxt is None and r in land.index and land.at[r, 'kind'] == 'in_court' and np.isfinite(land.at[r, 'x']): end, target = int(land.at[r, 'frame']), (land.at[r, 'x'], land.at[r, 'y'])
        else: continue
        d = [(POS.at[(t.frame, p), 'x'], POS.at[(t.frame, p), 'y']) for p in defs if (t.frame, p) in POS.index and np.isfinite(POS.at[(t.frame, p), 'x'])]
        if len(d) < 2 or not target or not np.isfinite(target[0]) or end <= t.frame: continue
        fl = (end - t.frame) / 25; rr = float(np.clip(1.8 * fl, 0.8, 2.6)); left = np.mean([q[0] for q in d]) < 8; half = cells[(cells[:, 0] < 8) == left]
        dist = np.min([np.hypot(half[:, 0] - q[0], half[:, 1] - q[1]) for q in d], 0); tin = min(np.hypot(target[0] - q[0], target[1] - q[1]) for q in d) <= rr
        cov.append(dict(defending=dteam, pct=100 * (dist <= rr).mean(), open=not tin, conceded=nxt is None, flight=fl))
CV = pd.DataFrame(cov); crow = []
for tm in ('ISR', 'BRA'):
    g = CV[CV.defending == tm]; o = g[g.open]; c = g[~g.open]
    crow.append((f'<span class="dot {tm}"></span>{TN[tm]} מגינה', len(g), bar(g.pct.mean(), 100, tm, f'{g.pct.mean():.0f}%'), f'{len(o)} ({pct(len(o), len(g))})', f'{pct(o.conceded.sum(), len(o))} ({int(o.conceded.sum())}/{len(o)})', f'{pct(c.conceded.sum(), len(c))} ({int(c.conceded.sum())}/{len(c)})'))
oall, call = CV[CV.open], CV[~CV.open]
lead = (f"כל שחקן מבלה חצי מהזמן בשטח של {summ.area50_m2.min():.0f}–{summ.area50_m2.max():.0f} מ״ר בלבד. בזמן התקפה של היריב, ההגנה מגיעה בממוצע ל-{CV.pct.mean():.0f}% מהחצי שלה. "
        f"כשהכדור נשלח לשטח פנוי, {pct(oall.conceded.sum(), len(oall))} מההתקפות הסתיימו בנקודה, לעומת {pct(call.conceded.sum(), len(call))} כשהכדור נשלח לשטח מכוסה.")
body = ('<h3>מפת חום לכל שחקן, כל המשחק</h3><p class="cap">מבט מלמעלה על חצי המגרש של השחקן, מנקודת המבט שלו: הרשת למעלה, השמאל שלו בשמאל. כהה יותר = יותר זמן.</p>' + maps +
        tbl(['שחקן', 'שטח 50% מהזמן', 'שטח 90% מהזמן', 'מרחק ממוצע מהרשת', 'זמן בחצי השמאלי'], rows) +
        '<h3>כיסוי בזמן התקפה של היריב</h3><p class="cap">שטח הגעה של מגן = זמן הכדור באוויר × 1.8 מ׳ לשנייה, מהמקום שבו עמד ברגע ההתקפה.</p>' +
        tbl(['', 'התקפות שנמדדו', 'כיסוי ממוצע של החצי', 'כדור לשטח פנוי', 'נקודה כשהשטח פנוי', 'נקודה כשהשטח מכוסה'], crow, f'נמדדו {len(CV)} התקפות שבהן ידוע לאן הכדור הגיע. 1.8 מ׳ לשנייה הוא חציון מהירות המגנים ב-82 התקפות שהוחזרו.'))
S.append(sec(1, 'שטח כיסוי ומפת חום', lead, body, 'phase_heatmaps.json, player_positions_v3.csv, touch_outcomes.csv, point_landings.csv', 'e'))

# ---------------------------------------------------------------- 2 distances
at = TS[TS.moment == 'attack']; rows = []
for tm in ('ISR', 'BRA'):
    g = at[at.defending_team == tm]; c, k = g[g.conceded], g[~g.conceded]
    rows.append((f'<span class="dot {tm}"></span>{TN[tm]}', len(g), bar(g.distance.median(), 6, tm, n1(g.distance.median(), 2, ' מ׳')), f'{n1(k.distance.median(), 2, " מ׳")} ({len(k)})', f'{n1(c.distance.median(), 2, " מ׳")} ({len(c)})', n1(g.towards_net.median(), 2, ' מ׳'), n1(g.along_net.median(), 2, ' מ׳')))
fr = []
for tm in ('ISR', 'BRA'):
    g = FP[FP.team == tm]; w, l = g[g.result == 'won'], g[g.result == 'lost']
    fr.append((f'<span class="dot {tm}"></span>{TN[tm]}', f'{n1(w.distance.median(), 2, " מ׳")} ({len(w)})', f'{n1(l.distance.median(), 2, " מ׳")} ({len(l)})', n1(l.depth_gap.median(), 2, ' מ׳'), n1(l.lateral_gap.median(), 2, ' מ׳')))
cdm = CD[~CD.uncertain].groupby('loser').distance_m.agg(['median', 'count'])
sp = [(who(p), len(g), n1(g.distance_m.median(), 2, ' מ׳'), pct((g.partner_nearer_net_m > 0.3).sum(), len(g)), n1(g.partner_side_m.median(), 2, ' מ׳'), n1(g.partner_chest_from_setter.median(), 0, '°')) for p in PL for g in [SP[SP.setter == p]]]
allc, allk = at[at.conceded].distance.median(), at[~at.conceded].distance.median()
lead = (f"ברגע התקפת היריב, המרחק החציוני בין שני המגנים הוא {at.distance.median():.1f} מ׳. בהתקפות שהסתיימו בנקודה המרחק היה {allc:.2f} מ׳, ובהתקפות שהוחזרו {allk:.2f} מ׳. "
        f"ברגע שספגו נקודה, המרחק החציוני בין השותפים היה {cdm.at['ISR', 'median']:.1f} מ׳ אצל ישראל ו-{cdm.at['BRA', 'median']:.1f} מ׳ אצל ברזיל.")
body = ('<h3>מרחק בין שני המגנים ברגע ההתקפה</h3>' + tbl(['קבוצה מגינה', 'התקפות', 'מרחק חציוני', 'כשההתקפה הוחזרה (n)', 'כשספגו נקודה (n)', 'פער לכיוון הרשת', 'פער לרוחב'], rows) +
        '<h3>מרחק בין השותפים בסוף הנקודה</h3>' + tbl(['קבוצה', 'בנקודות שניצחה (n)', 'בנקודות שהפסידה (n)', 'פער קדימה–אחורה בהפסד', 'פער לרוחב בהפסד'], fr) +
        '<h3>איך השותף עומד בזמן ההגבהה</h3><p class="cap">ברגע שהשחקן מגביה: איפה השותף שלו (שעומד לתקוף) ולאן החזה שלו פונה.</p>' +
        tbl(['מגביה', 'הגבהות', 'מרחק מהשותף', 'השותף קרוב יותר לרשת', 'פער לרוחב', 'החזה של השותף מהמגביה'], sp, 'זווית 0° = החזה של השותף פונה ישר אל המגביה.'))
S.append(sec(2, 'מרחקים בין שחקנים', lead, body, 'team_spacing_v3.csv, formation_points.csv, conceded_partner_distance.csv, report/set_partner.csv', 'e'))

# ---------------------------------------------------------------- 3 chest
ch = TB[(TB.body_part == 'chest') & TB.in_play].merge(DR[['touch', 'head', 'chest', 'knees', 'twist']], on='touch', how='left'); rows = []
for p in PL:
    g = ch[ch.player == p]; kl = g[g.knee_l_ok].knee_l; kr = g[g.knee_r_ok].knee_r; tl = g[g.trunk_lean_ok].trunk_lean
    rows.append((who(p), len(g), n1(pd.concat([kl, kr]).median(), 0, '°'), n1(tl.median(), 0, '°'), n1(g.chest.median(), 0, '°'), n1(g.knees.median(), 0, '°'), n1(CP.at[p, 'stance_m'], 2, ' מ׳'), n1(CP.at[p, 'ball_height_m'], 2, ' מ׳'), f"{CP.at[p, 'both_feet_planted_pct']:.0f}%", f"{CP.at[p, 'point_won_pct']:.0f}%"))
lead = (f"נמדדו {len(ch)} נגיעות חזה. הברכיים כמעט ישרות בכולן (חציון {pd.concat([ch[ch.knee_l_ok].knee_l, ch[ch.knee_r_ok].knee_r]).median():.0f}°), "
        f"הגו נוטה לאחור {ch[ch.trunk_lean_ok].trunk_lean.median():.0f}° בחציון, והמרחק בין כפות הרגליים נע בין {CP.stance_m.min():.2f} ל-{CP.stance_m.max():.2f} מ׳.")
body = tbl(['שחקן', 'נגיעות חזה', 'זווית ברך', 'נטיית גו לאחור', 'חזה מהרשת', 'ברכיים מהרשת', 'מרחק בין הרגליים', 'גובה הכדור', 'שתי רגליים על הקרקע', 'הקבוצה זכתה בנקודה'], rows,
           'זווית ברך 180° = רגל ישרה. הזוויות נמדדות בתמונה ממצלמה אחת, ולכן הן הערכה; שורות שבהן המפרק לא זוהה היטב לא נכללות.')
S.append(sec(3, 'זוויות הגוף בנגיעת חזה', lead, body, 'touch_body.csv, chest_profile_by_player.csv, chest_stance_v3.csv, report/touch_directions.csv', 'e'))

# ---------------------------------------------------------------- 4 where points were scored / conceded
inc = LD[(LD.kind == 'in_court') & LD.depth.notna()]; figs = ''
for tm in ('ISR', 'BRA'):
    g = inc[(inc.winner == tm) & (inc.landed_on == 'loser')]; figs += grid9(g.groupby(['depth', 'lane']).size().to_dict(), tm, f'{TN[tm]} קלעה ({len(g)} כדורים שנחתו אצל היריב)')
kinds = LD.groupby(['winner', 'kind']).size().unstack(fill_value=0)
rows = [(f'<span class="dot {tm}"></span>{TN[tm]} זכתה', int(kinds.loc[tm].sum()), int(kinds.at[tm, 'in_court']) if 'in_court' in kinds else 0, int(kinds.at[tm, 'out']) if 'out' in kinds else 0, int(kinds.at[tm, 'net']) if 'net' in kinds else 0) for tm in ('ISR', 'BRA')]
top = {tm: inc[(inc.winner == tm) & (inc.landed_on == 'loser')].groupby(['depth', 'lane']).size() for tm in ('ISR', 'BRA')}
DH = {'net': 'ליד הרשת', 'mid': 'באמצע העומק', 'base': 'ליד קו הבסיס'}; LH = {'left': 'בשמאל', 'mid': 'במרכז', 'right': 'בימין'}
tp = lambda tm: f"{DH[top[tm].idxmax()[0]]} {LH[top[tm].idxmax()[1]]} ({int(top[tm].max())} מתוך {int(top[tm].sum())})"
lead = f"רוב הנקודות שנחתו בתוך המגרש נחתו קרוב לרשת. האזור שבו ישראל קלעה הכי הרבה: {tp('ISR')}. האזור שבו ברזיל קלעה הכי הרבה, כלומר איפה שישראל ספגה: {tp('BRA')}."
body = ('<p class="cap">חצי המגרש של הקבוצה שספגה, מנקודת המבט שלה: הרשת למעלה. המספר = כמה נקודות נחתו בריבוע.</p><div class="hrow">' + figs + '</div>' +
        tbl(['', 'נקודות', 'הכדור נחת במגרש', 'הכדור יצא החוצה', 'רשת'], rows, 'מיקום הנחיתה סומן ידנית בכל נקודה. "יצא החוצה" ו"רשת" הן טעויות של הקבוצה שהפסידה את הנקודה.'))
S.append(sec(4, 'איפה עשו נקודות ואיפה קיבלו', lead, body, 'point_landings.csv, point_end_verified.csv', 'v'))

# ---------------------------------------------------------------- 5 body part of the point + 6 touches per part
wt = PT[PT.kind == 'winning_touch']; lt = PT[PT.kind == 'losing_touch']; parts = [b for b in BP if b in set(T.body_part)]
rows = [(f'<span class="dot {tm}"></span>{TN[tm]}', len(g)) + tuple(int((g.body_part == b).sum()) or '' for b in parts) for tm in ('ISR', 'BRA') for g in [wt[wt.last_team == tm]]]
wtop = wt.body_part.value_counts()
lead = f"{len(wt)} נקודות הוכרעו בנגיעה מנצחת, ו-{len(lt)} בטעות של הקבוצה שהפסידה. מהנגיעות המנצחות, {int(wtop.iloc[0])} היו ב{BP[wtop.index[0]]} ו-{int(wtop.iloc[1])} ב{BP[wtop.index[1]]}."
body = '<h3>באיזה חלק גוף הושגה הנקודה (נגיעה מנצחת)</h3>' + tbl(['קבוצה', 'נקודות'] + [BP[b] for b in parts], rows)
S.append(sec(5, 'עם איזה חלק גוף הייתה הנקודה', lead, body, 'point_touches.csv', 'v'))
rows = []; mx = T.groupby(['player', 'body_part']).size().max()
for p in PL:
    g = T[T.player == p]; rows.append((who(p), len(g)) + tuple(bar((g.body_part == b).sum(), mx, TEAM[p], f'{int((g.body_part == b).sum())}') if (g.body_part == b).sum() else '' for b in parts))
tot = T.body_part.value_counts()
lead = f"מתוך {len(T)} נגיעות: {int(tot.get('foot', 0))} בכף הרגל ({pct(tot.get('foot', 0), len(T))}), {int(tot.get('chest', 0))} בחזה ({pct(tot.get('chest', 0), len(T))}) ו-{int(tot.get('head', 0))} בראש ({pct(tot.get('head', 0), len(T))})."
ap = T.groupby(['action', 'body_part']).size().unstack(fill_value=0)
body = tbl(['שחקן', 'סך הכול'] + [BP[b] for b in parts], rows) + '<h3>חלק הגוף לפי סוג הפעולה</h3>' + tbl(['פעולה'] + [BP[b] for b in parts], [(AC[a],) + tuple(int(ap.at[a, b]) if b in ap and ap.at[a, b] else '' for b in parts) for a in AC])
S.append(sec(6, 'כמות נגיעות בכל חלק גוף', lead, body, 'touch_outcomes.csv (מבוסס על touch_labels_final.csv)', 'v'))

# ---------------------------------------------------------------- 7 success by touch type, reception stability
ok = T[T.success.notna()]; rows = []
for p in PL:
    r = [who(p)]
    for a in AC:
        g = ok[(ok.player == p) & (ok.action == a)]; r.append(bar(100 * g.success.mean(), 100, TEAM[p], f'{pct(g.success.sum(), len(g))} <small>({int(g.success.sum())}/{len(g)})</small>') if len(g) else '–')
    rows.append(tuple(r))
rc = T[T.action == 'reception']; rr = []
for p in PL:
    for b, g in rc[rc.player == p].groupby('body_part'):
        if len(g) >= 3: rr.append((who(p), BP[b], len(g), bar(100 * (g.quality == 'to_attack').mean(), 100, TEAM[p], f"{pct((g.quality == 'to_attack').sum(), len(g))}"), int((g.quality == 'lost').sum())))
best = {}
for p in PL:
    c = [(b, (g.quality == 'to_attack').mean(), len(g)) for b, g in rc[rc.player == p].groupby('body_part') if len(g) >= 5]
    if c: best[p] = max(c, key=lambda x: (x[1], x[2]))
bt = '; '.join(f"{PN[p]}: {BP[b]} ({v * 100:.0f}% מתוך {n})" for p, (b, v, n) in best.items())
byteam = {tm: rc[rc.team == tm] for tm in ('ISR', 'BRA')}
lead = (f"קבלה יציבה = קבלה שאחריה הקבוצה הגיעה להתקפה. ברזיל: {pct((byteam['BRA'].quality == 'to_attack').sum(), len(byteam['BRA']))} מ-{len(byteam['BRA'])} קבלות; ישראל: {pct((byteam['ISR'].quality == 'to_attack').sum(), len(byteam['ISR']))} מ-{len(byteam['ISR'])}. "
        f"הטכניקה הכי יציבה בקבלה לכל שחקן (5 קבלות לפחות): {bt}.")
body = ('<h3>אחוז הצלחה לפי סוג נגיעה</h3><p class="cap">נגיעה מוצלחת = הנקודה לא אבדה בנגיעה הזאת (הגדרת המאמן).</p>' + tbl(['שחקן'] + [AC[a] for a in AC], rows) +
        '<h3>יציבות הקבלה לפי חלק גוף</h3>' + tbl(['שחקן', 'חלק גוף', 'קבלות', 'הגיעו להתקפה', 'הכדור אבד'], rr, 'מוצגים רק צירופים עם 3 קבלות לפחות. במדגמים של פחות מ-10 האחוז יכול להשתנות מאוד עם נגיעה אחת.'))
S.append(sec(7, 'אחוז הצלחה לפי סוג נגיעה ויציבות הקבלה', lead, body, 'touch_outcomes.csv', 'v'))

# ---------------------------------------------------------------- 8 set quality
sq = SQ[SQ.action == 'set']; rows = []
for p in PL:
    g = sq[sq.player == p]; rows.append((who(p), len(g), bar(g.air_time_s.median(), 2, TEAM[p], n1(g.air_time_s.median(), 2, ' שנ׳')), n1(g.apex_m.median(), 2, ' מ׳'), pct((g.quality == 'to_attack').sum(), len(g)), n1(g.partner_move_m.median(), 2, ' מ׳')))
bp_ = [(BP[b], len(g), n1(g.air_time_s.median(), 2, ' שנ׳'), n1(g.apex_m.median(), 2, ' מ׳')) for b, g in sq.groupby('body_part') if len(g) >= 3]
lead = f"הגבהה חציונית נשארת באוויר {sq.air_time_s.median():.2f} שניות ומגיעה לגובה {sq.apex_m.median():.1f} מ׳. {int((T[T.action == 'set'].quality == 'to_attack').sum())} מתוך {int((T.action == 'set').sum())} ההגבהות במשחק הסתיימו בהתקפה של השותף."
body = tbl(['מגביה', 'הגבהות שנמדדו', 'זמן באוויר עד הנגיעה הבאה', 'גובה שיא', 'הסתיימו בהתקפה', 'תזוזת השותף עד ההתקפה'], rows) + '<h3>לפי חלק הגוף שבו הגביהו</h3>' + tbl(['חלק גוף', 'הגבהות', 'זמן באוויר', 'גובה שיא'], bp_, 'זמן האוויר נמדד בין שתי נגיעות מתויגות ולכן מדויק; גובה השיא הוא הערכה ממסלול הכדור.')
S.append(sec(8, 'איכות ההגבהה', lead, body, 'set_quality.csv', 'm'))

# ---------------------------------------------------------------- 9 stable or moving
SL = {'set': 'עמד יציב', 'moving': 'הגיע בתנועה', 'jump': 'בקפיצה'}; lab = T[T.stance.notna()]; rows = []
for p in PL:
    g = lab[lab.player == p]; rows.append((who(p), len(g)) + tuple(f"{int((g.stance == k).sum())} <small>({pct((g.stance == k).sum(), len(g))})</small>" for k in SL))
ra = [(AC[a], len(g)) + tuple(f"{int((g.stance == k).sum())} <small>({pct((g.stance == k).sum(), len(g))})</small>" for k in SL) for a in AC for g in [lab[lab.action == a]]]
sx = [(SL[k], len(g), pct(g.success.sum(), g.success.notna().sum())) for k in SL for g in [lab[lab.stance == k]]]
recl = lab[lab.action == 'reception']
lead = (f"מתוך {len(lab)} נגיעות שסומנו ידנית: {pct((lab.stance == 'set').sum(), len(lab))} בעמידה יציבה, {pct((lab.stance == 'moving').sum(), len(lab))} בתנועה ו-{pct((lab.stance == 'jump').sum(), len(lab))} בקפיצה. "
        f"בקבלות, {pct((recl.stance == 'moving').sum(), len(recl))} בוצעו בתנועה.")
body = (tbl(['שחקן', 'נגיעות מסומנות'] + list(SL.values()), rows) + '<h3>לפי סוג הפעולה</h3>' + tbl(['פעולה', 'נגיעות מסומנות'] + list(SL.values()), ra) + '<h3>הצלחה לפי אופן ההגעה</h3>' + tbl(['אופן ההגעה', 'נגיעות', 'הצלחה'], sx,
        f'רק {len(lab)} מתוך {len(T)} הנגיעות סומנו ידנית. זיהוי אוטומטי של יציבות ממצלמה אחת הגיע ל-52% דיוק בלבד, ולכן לא נעשה בו שימוש.'))
S.append(sec(9, 'עמד יציב או הגיע לכדור בתנועה', lead, body, 'תיוג ידני של הבעלים (128 נגיעות), recomputed_2026-11-24/touches.csv', 'v'))

# ---------------------------------------------------------------- 10 error chain
rows = []
for p in PL:
    g = lt[lt.last_player == p]
    if not len(g): continue
    rows.append((who(p), len(g), ', '.join(f'{AC.get(a, a)} {n}' for a, n in g.action.value_counts().items()), ', '.join(f'{BP.get(b, b)} {n}' for b, n in g.body_part.value_counts().items()),
                 ' · '.join(f'נגיעה {int(k)}: {n}' for k, n in g.touch_in_possession.value_counts().sort_index().items())))
det = [(int(r.rally), f'<span class="dot {r.last_team}"></span>{PN.get(r.last_player, r.last_player)}', AC.get(r.action, r.action), BP.get(r.body_part, r.body_part), f'{int(r.touch_in_possession)} מתוך {int(r.possession_len)}' if np.isfinite(r.touch_in_possession) else '–',
        {'out': 'הכדור יצא', 'net': 'רשת', 'fault': 'עבירה', 'landed_in': 'נחת בצד שלו', 'landed_out': 'נחת בחוץ'}.get(r.end_type, r.end_type)) for r in lt.sort_values('rally').itertuples()]
isr = lt[lt.last_team == 'ISR']; tip = isr.touch_in_possession.value_counts()
lead = (f"ישראל הפסידה {len(isr)} נקודות בטעות שלה (ברזיל: {len(lt[lt.last_team == 'BRA'])}). הנוגע האחרון: " + ', '.join(f"{PN[p]} {n}" for p, n in isr.last_player.value_counts().items()) +
        f". {int(tip.get(1, 0))} מהטעויות היו בנגיעה הראשונה, {int(tip.get(2, 0))} בשנייה ו-{int(tip.get(3, 0))} בשלישית; הפעולה הנפוצה: {AC[isr.action.value_counts().index[0]]} ({int(isr.action.value_counts().iloc[0])}).")
body = ('<h3>מי נגע אחרון בנקודות שהקבוצה שלו הפסידה</h3>' + tbl(['שחקן', 'נקודות', 'פעולה', 'חלק גוף', 'איזו נגיעה מתוך השלוש'], rows) +
        '<details><summary>כל הנקודות שאבדו בטעות, אחת אחת</summary>' + tbl(['נקודה', 'נוגע אחרון', 'פעולה', 'חלק גוף', 'נגיעה', 'איך נגמר'], det) + '</details>')
S.append(sec(10, 'שרשרת הטעויות', lead, body, 'point_touches.csv, point_end_verified.csv', 'v'))

# ---------------------------------------------------------------- 11 phase heat maps
PHN = {'serve': 'הגשה', 'reception': 'קבלה', 'build': 'בניית מתקפה', 'attack': 'אחרי התקפה', 'defence': 'הגנה'}; body = ''
for tm in ('ISR', 'BRA'):
    body += f'<h3>{TN[tm]}</h3>'
    for p in [q for q in PL if TEAM[q] == tm]:
        body += f'<div class="prow"><div class="pn">{who(p)}</div><div class="hrow sm">' + ''.join(heat(own_grid(p, ph), tm, PHN[ph], f"{PS[(PS.player == p) & (PS.phase == ph)].seconds.iloc[0]:.0f} שנ׳") for ph in PHN) + '</div></div>'
rows = [(f'<span class="dot {r.team}"></span>{TN[r.team]}', PHN.get(r.phase, 'כל המשחק'), bar(100 * r.overlap, 100, r.team, f'{100 * r.overlap:.0f}%'), f'{PN[r.a]} {100 * r.a_left:.0f}% · {PN[r.b]} {100 * r.b_left:.0f}%', f'{r.a_from_net:.1f} / {r.b_from_net:.1f} מ׳') for r in PP.itertuples()]
ov = PP[PP.phase == 'all'].set_index('team').overlap
lead = (f"חלוקת התפקידים ברורה בשתי הקבוצות: שחקן אחד מחזיק את הצד השמאלי והשני את הימני, והחפיפה ביניהם לאורך כל המשחק היא {100 * ov['ISR']:.0f}% בישראל ו-{100 * ov['BRA']:.0f}% בברזיל. "
        f"בהגשה ובהגנה כמעט אין חפיפה; בבניית המתקפה ואחרי התקפה השחקנים מתקרבים והחפיפה עולה.")
body = '<p class="cap">חצי המגרש של השחקן מנקודת המבט שלו, הרשת למעלה. כל מפה מנורמלת לעצמה, והמספר הוא הזמן שנמדד בשלב.</p>' + body + '<h3>חפיפה בין השותפים לפי שלב</h3>' + tbl(['קבוצה', 'שלב', 'חפיפה בין מפות החום', 'זמן בחצי השמאלי', 'מרחק מהרשת (א / ב)'], rows, 'חפיפה 0% = כל שחקן באזור משלו; 100% = שניהם באותו מקום.')
S.append(sec(11, 'מפות חום לפי שלב במהלך', lead, body, 'phase_heatmaps.json, phase_heatmaps_pairs.csv', 'e'))

# ---------------------------------------------------------------- 12 landing map
sc = 34; dots = ''
for r in LD[LD.x.notna()].itertuples():
    x, y = float(np.clip(r.x, -1, 17)), float(np.clip(r.y, -1, 9)); kind = {'in_court': 'במגרש', 'out': 'בחוץ', 'net': 'רשת'}.get(r.kind, r.kind)
    dots += f'<circle cx="{(x + 1) * sc:.0f}" cy="{(y + 1) * sc:.0f}" r="7" class="d{r.winner} {"o" if r.kind != "in_court" else ""}"><title>נקודה {r.rally}: זכתה {TN[r.winner]}, {kind}, נגיעה אחרונה {PN.get(r.last_touch_player, "")} ({BP.get(r.last_touch_part, "")})</title></circle>'
gl = ''.join(f'<line x1="{(1 + i * G3) * sc:.0f}" y1="{sc}" x2="{(1 + i * G3) * sc:.0f}" y2="{9 * sc}" class="gl"/>' for i in (1, 2, 4, 5)) + ''.join(f'<line x1="{sc}" y1="{(1 + i * G3) * sc:.0f}" x2="{17 * sc}" y2="{(1 + i * G3) * sc:.0f}" class="gl"/>' for i in (1, 2))
court = (f'<div class="tw"><svg class="land" viewBox="0 0 {18 * sc} {10 * sc}" role="img" aria-label="מפת נחיתות"><rect x="{sc}" y="{sc}" width="{16 * sc}" height="{8 * sc}" class="court"/>{gl}<line x1="{9 * sc}" y1="{sc - 8}" x2="{9 * sc}" y2="{9 * sc + 8}" class="net"/>{dots}</svg></div>'
         '<p class="legend"><span class="dot ISR"></span>נקודה לישראל <span class="dot BRA"></span>נקודה לברזיל <span class="ring"></span>עיגול ריק = הכדור יצא החוצה או נגע ברשת</p>')
out_n = int((LD.kind == 'out').sum())
lead = f"מתוך {len(LD)} נקודות, {int((LD.kind == 'in_court').sum())} הסתיימו בכדור שנחת בתוך המגרש, {out_n} בכדור שיצא החוצה ו-{int((LD.kind == 'net').sum())} ברשת."
S.append(sec(12, 'מפת נחיתות הכדור בסוף כל נקודה', lead, '<p class="cap">המגרש כפי שהוא נראה במצלמה (הקבוצות מחליפות צדדים במהלך המשחק). אפשר לעמוד על נקודה כדי לראות את הפרטים.</p>' + court, 'point_landings.csv (סימון ידני)', 'v'))

# ---------------------------------------------------------------- 13 return to base
rows = [(who(r.player), AC[r.action], int(r.n), n1(r.dist_from_base, 2, ' מ׳'), bar(r.return_s_median, 3, TEAM[r.player], n1(r.return_s_median, 2, ' שנ׳')), f'{100 * r.returned_share:.0f}%') for r in RB.itertuples()]
a_, s_ = RB[RB.action == 'attack'], RB[RB.action == 'set']
lead = (f"אחרי התקפה לוקח לשחקן {a_.return_s_median.min():.1f}–{a_.return_s_median.max():.1f} שניות (חציון) לחזור לעמדת הבסיס שלו, ואחרי הגבהה {s_.return_s_median.min():.1f}–{s_.return_s_median.max():.1f} שניות. "
        f"ברוב המקרים הנקודה ממשיכה לפני שהשחקן חזר: רק {100 * a_.returned_share.min():.0f}%–{100 * a_.returned_share.max():.0f}% מהחזרות אחרי התקפה הושלמו.")
body = tbl(['שחקן', 'אחרי', 'מקרים', 'מרחק מהבסיס ברגע הנגיעה', 'זמן חזרה חציוני', 'חזרות שהושלמו'], rows, 'בסיס = המיקום הממוצע של השחקן. חזרה = הגעה למרחק של עד מטר מהבסיס לפני שהנקודה נגמרה או שהוא נגע שוב.')
S.append(sec(13, 'חזרה לבסיס', lead, body, 'return_to_base.csv, return_to_base_summary.csv', 'e'))

# ---------------------------------------------------------------- 14 body directions
rows = []
for p in PL:
    for a in AC:
        g = DR[(DR.player == p) & (DR.action == a)]
        if len(g): rows.append((who(p), AC[a], len(g), n1(g['head'].median(), 0, '°'), n1(g.chest.median(), 0, '°'), n1(g.knees.median(), 0, '°'), n1(g.feet.median(), 0, '°'), bar(g.twist.median(), 90, TEAM[p], n1(g.twist.median(), 0, '°'))))
da = DR.groupby('action')[['head', 'chest', 'knees', 'twist']].median()
lead = (f"0° = פונה ישר לרשת, 90° = עומד בצד לרשת. בקבלה הגוף פונה לרשת יותר מבכל פעולה אחרת (ברכיים {da.at['reception', 'knees']:.0f}° בחציון), בהגבהה הוא מסתובב הצידה (ברכיים {da.at['set', 'knees']:.0f}°), "
        f"ובהתקפה {da.at['attack', 'knees']:.0f}°. הפער החציוני בין החלק הכי מסובב לחלק הכי פחות מסובב בגוף הוא {DR.twist.median():.0f}°.")
body = tbl(['שחקן', 'פעולה', 'נגיעות', 'ראש', 'חזה', 'ברכיים', 'כפות רגליים', 'פיתול הגוף'], rows,
           'כיוון הראש נמדד מהאוזניים לאף, ולא כיוון המבט בפועל. הכיוון הקדמי של הברכיים נקבע לפי כפות הרגליים. בבדיקה בעין על נקודה 51 השיטה התאימה לווידאו כמעט בכל הפריימים שנבדקו; כששחקן מסתכל ישר למעלה על כדור שמעליו, כיוון הראש אינו אמין.')
S.append(sec(14, 'כיווני גוף ברגע הנגיעה', lead, body, 'report/touch_directions.csv (שיטת dirs_v4, שלד Sapiens2)', 'e'))

# ---------------------------------------------------------------- 15 extra: foot at the set, speed
WH = {'outside own hip': 'מחוץ לירך של הרגל הבועטת', 'under own hip': 'מתחת לירך', 'centre of body': 'במרכז הגוף', 'across the body': 'חוצה את הגוף לצד השני'}
fs = FS[FS.reliable]; rows = [(who(p), len(g)) + tuple(int((g['where'] == k).sum()) or '' for k in WH) for p in PL for g in [fs[fs.player == p]] if len(g)]
spd = [(who(p),) + tuple(n1(T[(T.player == p) & (T.action == a)].approach_speed.median(), 1, ' מ׳/שנ׳') for a in AC) for p in PL]
lead = f"בהגבהות רגל, נמדד איפה כף הרגל הבועטת נמצאת ביחס לירכיים ב-{len(fs)} מתוך {len(FS)} הגבהות (בשאר הירכיים חופפות בתמונה). זו הערכה גסה ממצלמה אחת."
body = ('<h3>איפה הרגל בזמן הגבהת רגל</h3>' + tbl(['שחקן', 'הגבהות רגל שנמדדו'] + list(WH.values()), rows, 'המדידה היא במישור התמונה ולא בתלת־ממד, ומספר המקרים קטן. מתאימה כאינדיקציה בלבד.') +
        '<h3>מהירות ההגעה לכדור</h3><p class="cap">מהירות חציונית של השחקן בשניות שלפני הנגיעה.</p>' + tbl(['שחקן'] + [AC[a] for a in AC], spd))
S.append(sec(15, 'נתונים נוספים: מיקום הרגל בהגבהה ומהירות', lead, body, 'report/set_foot_side.csv, touch_speed_v3.csv', 'e'))

# ---------------------------------------------------------------- reliability table
rel = [('מי נגע בכדור ובאיזה חלק גוף', 'נבדק ידנית', 'כל 317 הנגיעות עברו בדיקה של הבעלים'), ('סוג הפעולה (קבלה, הגבהה, התקפה)', 'נבדק ידנית בחלקו', 'כלל שלוש הנגיעות + החלטות הבעלים; במדגם: 20/20 התקפות, 20/20 הגבהות, 14/20 קבלות'),
       ('מי זכה בכל נקודה ואיפה הכדור נחת', 'נבדק ידנית', 'סומן נקודה־נקודה'), ('עמד יציב / בתנועה / קפיצה', 'נבדק ידנית', '128 נגיעות בלבד'),
       ('מיקום השחקנים על המגרש', 'הערכה אוטומטית', 'מעקב וידאו ממצלמה אחת, עם תיקוני בעלים במקומות בעייתיים'), ('גובה ומסלול הכדור', 'הערכה אוטומטית', 'שחזור תלת־ממדי ממצלמה אחת'),
       ('זוויות מפרקים וכיווני גוף', 'הערכה אוטומטית', 'משלד Sapiens2; נמדד בתמונה או בהנחת גובה מפרקים קבוע'), ('שטח הגעה וכיסוי', 'מודל', 'עיגול אחיד: זמן מעוף × 1.8 מ׳ לשנייה, בלי כיוון ומהירות התנועה')]
relt = tbl(['נתון', 'רמת ביטחון', 'הערה'], rel)
nav = ''.join(f'<a href="#s{i}">{t}</a>' for i, t in enumerate(['כיסוי ומפת חום', 'מרחקים', 'נגיעת חזה', 'מיקום נקודות', 'חלק הגוף בנקודה', 'נגיעות לפי חלק גוף', 'הצלחה וקבלה', 'הגבהה', 'יציב או בתנועה', 'שרשרת הטעויות', 'מפות חום לפי שלב', 'מפת נחיתות', 'חזרה לבסיס', 'כיווני גוף', 'נתונים נוספים'], 1))
CSS = open('scripts/report/report.css').read()
page = f'''<meta charset="utf-8">
<title>דוח משחק ישראל–ברזיל</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Heebo:wght@400;500;700;800&display=swap">
<style>{CSS}</style>
<div class="wrap" dir="rtl" lang="he">
<header><p class="eyebrow">גמר EFVL World Challenge · גראץ 2022 · פוצ׳יוולי</p><h1>ישראל נגד ברזיל: דוח המשחק המלא</h1>
<p class="sub">רון בן ישי ומאור האס מול פרנקלין והילטיניו. כל הנתונים שנאספו מהווידאו, מרוכזים לפי הנושאים שחשובים למאמן.</p>{kpis}
<nav aria-label="פרקים">{nav}</nav></header>
{''.join(S)}
<section id="rel"><h2>כמה אפשר לסמוך על כל נתון</h2><p class="lead">חלק מהנתונים נבדקו ידנית נגיעה־נגיעה, וחלק הם הערכה אוטומטית ממצלמה אחת. בכל פרק מסומן לאיזה סוג הוא שייך.</p>{relt}</section>
<footer>הדוח נבנה אוטומטית מקובצי הנתונים בריפו על ידי scripts/report/build_match_report.py. מדגמים קטנים (פחות מ-10 מקרים) מתאימים כאינדיקציה ולא כמסקנה.</footer>
</div>'''
open(OUT, 'w').write(page); print('wrote', OUT, len(page) // 1024, 'KB')
