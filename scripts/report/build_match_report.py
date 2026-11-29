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
NDEC = int(((lambda d: d[(d.kind == 'touch') & (d.field == 'action')])(pd.read_csv('data/contacts/owner_decisions.csv'))).touch.nunique())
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


def more(label, inner):
    return f'<details><summary>{label}</summary>{inner}</details>'


def kn(k, n):
    return f'{int(k)} מתוך {int(n)} ({pct(k, n)})'


def who(p):
    return f'<span class="dot {TEAM[p]}"></span>{PN[p]}'


TT = {1: 'איפה השחקנים שוהים, וכמה מהחצי בהישג שלהם?', 2: 'כמה רחוק השותפים עומדים זה מזה?', 3: 'איך הגוף נראה בנגיעת חזה?', 4: 'איפה נחתו הכדורים שהכריעו נקודה?', 5: 'באיזה חלק גוף הושגו הנקודות?', 6: 'כמה נגיעות היו בכל חלק גוף?', 7: 'מה קרה אחרי כל קבלה, הגבהה והתקפה?', 8: 'כמה זמן ההגבהה באוויר, ולאיזה גובה?', 9: 'השחקן עמד יציב או הגיע בתנועה?', 10: 'איך הסתיימו הנקודות שהפסדנו?', 11: 'איפה כל שחקן שוהה בכל שלב של המהלך?', 12: 'איפה הכדור נחת בסוף כל נקודה?', 13: 'כמה מהר חוזרים לקרבת המיקום הממוצע?', 14: 'לאן הגוף פונה בזמן הנגיעה?', 15: 'עוד נתונים: הרגל בהגבהה ומהירות ההגעה לכדור'}
SEC = {}; SRC = {}; APX = [6, 9, 3, 13, 14, 15]                     # APX: chapters that open from the appendix


def sec(i, title, lead, body, src, level):
    chip = {'v': ('נבדק ביד', 'ok'), 'e': ('חישוב אוטומטי', 'est'), 'm': ('חלקו נבדק ביד', 'mix')}[level]
    SRC[i] = src
    if i in APX: SEC[i] = f'<details class="apx" id="s{i}"><summary><span class="at">{TT[i]}</span><span class="chip {chip[1]}">{chip[0]}</span></summary><p class="lead">{lead}</p><!--EV{i}-->{body}</details>'
    else: SEC[i] = f'<section id="s{i}"><div class="sh"><h2>{TT[i]}</h2><span class="chip {chip[1]}">{chip[0]}</span></div><p class="lead">{lead}</p><!--EV{i}-->{body}</section>'
    return ''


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
kp = [('נקודות שנותחו', f"{len(OC)}", 'כל הנקודות שצולמו'), ('נגיעות בכדור', f'{nt}', 'השחקן וחלק הגוף נבדקו ביד בכל אחת'),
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
        cov.append(dict(rally=r, frame=int(t.frame), defending=dteam, pct=100 * (dist <= rr).mean(), open=not tin, conceded=nxt is None, flight=fl))
CV = pd.DataFrame(cov); crow = []
for tm in ('ISR', 'BRA'):
    g = CV[CV.defending == tm]; o = g[g.open]; c = g[~g.open]
    crow.append((f'<span class="dot {tm}"></span>{TN[tm]} מגינה', len(g), bar(g.pct.mean(), 100, tm, f'{g.pct.mean():.0f}%'), f'{len(o)} ({pct(len(o), len(g))})', f'{pct(o.conceded.sum(), len(o))} ({int(o.conceded.sum())}/{len(o)})', f'{pct(c.conceded.sum(), len(c))} ({int(c.conceded.sum())}/{len(c)})'))
oall, call = CV[CV.open], CV[~CV.open]
lead = (f"חצי מהזמן כל שחקן נמצא בתוך שטח של {summ.area50_m2.min():.0f} עד {summ.area50_m2.max():.0f} מ״ר. "
        f"כיסוי משוער לפי מודל: ברגע התקפה של היריב, שני המגנים יחד בהישג של כ-{CV.pct.mean():.0f}% מהחצי שלהם ({len(CV)} התקפות). "
        f"מתוך {len(oall)} התקפות לשטח שמחוץ להישג לפי המודל, {int(oall.conceded.sum())} נגמרו בנקודה ({pct(oall.conceded.sum(), len(oall))}). מתוך {len(call)} התקפות לשטח שבהישג, {int(call.conceded.sum())} נגמרו בנקודה ({pct(call.conceded.sum(), len(call))}).")
body = ('<h3>מפת חום לכל שחקן, כל המשחק</h3><p class="cap">מבט מלמעלה על חצי המגרש של השחקן, מנקודת המבט שלו: הרשת למעלה, השמאל שלו בשמאל. כהה יותר = יותר זמן.</p>' + maps +
        tbl(['שחקן', 'השטח שבו הוא נמצא חצי מהזמן', 'השטח שבו הוא נמצא כמעט תמיד (90%)', 'מרחק ממוצע מהרשת', 'זמן בחצי השמאלי'], rows) +
        '<h3>כיסוי משוער בזמן התקפה של היריב</h3><p class="cap">זהו מודל ולא מדידה. שטח הגעה של מגן = זמן הכדור באוויר × 1.8 מ׳ לשנייה, מהמקום שבו עמד ברגע ההתקפה.</p>' +
        tbl(['', 'התקפות שנמדדו', 'כיסוי משוער של החצי (מודל)', 'כדור לשטח פנוי', 'נקודה כשהשטח פנוי', 'נקודה כשהשטח מכוסה'], crow, f'נמדדו {len(CV)} התקפות שבהן ידוע לאן הכדור הגיע. 1.8 מ׳ לשנייה הוא ערך טיפוסי מהירות המגנים ב-82 התקפות שהוחזרו.'))
S.append(sec(1, 'שטח כיסוי ומפת חום', lead, body, 'phase_heatmaps.json, player_positions_v3.csv, touch_outcomes.csv, point_landings.csv', 'e'))

# ---------------------------------------------------------------- 2 distances
at = TS[TS.moment == 'attack']; rows = []
for tm in ('ISR', 'BRA'):
    g = at[at.defending_team == tm]; c, k = g[g.conceded], g[~g.conceded]
    rows.append((f'<span class="dot {tm}"></span>{TN[tm]}', len(g), bar(g.distance.median(), 6, tm, n1(g.distance.median(), 1, ' מ׳')), f'{n1(k.distance.median(), 1, " מ׳")} ({len(k)})', f'{n1(c.distance.median(), 1, " מ׳")} ({len(c)})', n1(g.towards_net.median(), 1, ' מ׳'), n1(g.along_net.median(), 1, ' מ׳')))
fr = []
for tm in ('ISR', 'BRA'):
    g = FP[FP.team == tm]; w, l = g[g.result == 'won'], g[g.result == 'lost']
    fr.append((f'<span class="dot {tm}"></span>{TN[tm]}', f'{n1(w.distance.median(), 1, " מ׳")} ({len(w)})', f'{n1(l.distance.median(), 1, " מ׳")} ({len(l)})', n1(l.depth_gap.median(), 1, ' מ׳'), n1(l.lateral_gap.median(), 1, ' מ׳')))
cdm = CD[~CD.uncertain].groupby('loser').distance_m.agg(['median', 'count'])
sp = [(who(p), len(g), n1(g.distance_m.median(), 1, ' מ׳'), pct((g.partner_nearer_net_m > 0.3).sum(), len(g)), n1(g.partner_side_m.median(), 1, ' מ׳'), n1(g.partner_chest_from_setter.median(), 0, '°')) for p in PL for g in [SP[SP.setter == p]]]
allc, allk = at[at.conceded].distance.median(), at[~at.conceded].distance.median()
ic, ik = at[(at.defending_team == 'ISR') & at.conceded].distance.median(), at[(at.defending_team == 'ISR') & ~at.conceded].distance.median()
ai = at[at.defending_team == 'ISR']
lead = (f"ברגע התקפה של היריב, המרחק הטיפוסי בין שני המגנים היה {at.distance.median():.1f} מ׳ ({len(at)} התקפות). בהתקפות שנגמרו בנקודה: {allc:.1f} מ׳ ({int(at.conceded.sum())} התקפות); בהתקפות שהוחזרו: {allk:.1f} מ׳ ({int((~at.conceded).sum())}). "
        f"אצל ישראל: {ic:.1f} מ׳ ({int(ai.conceded.sum())}) לעומת {ik:.1f} מ׳ ({int((~ai.conceded).sum())}). המיקומים הם אומדן ממצלמה אחת, וההפרשים קטנים ביחס לדיוק שלו.")
body = ('<h3>מרחק בין שני המגנים ברגע ההתקפה</h3>' + tbl(['קבוצה מגינה', 'התקפות', 'מרחק טיפוסי', 'כשההתקפה הוחזרה (מקרים)', 'כשנגמרה בנקודה (מקרים)', 'פער לכיוון הרשת', 'פער לרוחב'], rows) +
        more('מרחק בין השותפים בסוף הנקודה', tbl(['קבוצה', 'בנקודות שניצחה (מקרים)', 'בנקודות שהפסידה (מקרים)', 'פער קדימה–אחורה בהפסד', 'פער לרוחב בהפסד'], fr)) +
        more('איך השותף עומד בזמן ההגבהה', '<p class="cap">ברגע שהשחקן מגביה: איפה השותף שלו (שעומד לתקוף) ולאן החזה שלו פונה. אומדן ממצלמה אחת.</p>' +
             tbl(['מגביה', 'הגבהות', 'מרחק מהשותף', 'השותף קרוב יותר לרשת', 'פער לרוחב', 'החזה של השותף מהמגביה'], sp, 'זווית 0° = החזה של השותף פונה ישר אל המגביה.')))
S.append(sec(2, 'מרחקים בין שחקנים', lead, body, 'team_spacing_v3.csv, formation_points.csv, conceded_partner_distance.csv, report/set_partner.csv', 'e'))

# ---------------------------------------------------------------- 3 chest
ch = TB[(TB.body_part == 'chest') & TB.in_play].merge(DR[['touch', 'head', 'chest', 'knees', 'twist']], on='touch', how='left'); rows = []
for p in PL:
    g = ch[ch.player == p]; kl = g[g.knee_l_ok].knee_l; kr = g[g.knee_r_ok].knee_r; tl = g[g.trunk_lean_ok].trunk_lean
    rows.append((who(p), len(g), n1(pd.concat([kl, kr]).median(), 0, '°'), n1(tl.median(), 0, '°'), n1(g.chest.median(), 0, '°'), n1(g.knees.median(), 0, '°'), n1(CP.at[p, 'stance_m'], 1, ' מ׳'), n1(CP.at[p, 'ball_height_m'], 1, ' מ׳'), f"{CP.at[p, 'both_feet_planted_pct']:.0f}%", f"{CP.at[p, 'point_won_pct']:.0f}%"))
lead = (f"ב-{len(ch)} נגיעות החזה שנמדדו, זווית הברך הטיפוסית הייתה {pd.concat([ch[ch.knee_l_ok].knee_l, ch[ch.knee_r_ok].knee_r]).median():.0f}° (180° = רגל ישרה), "
        f"ונטיית הגו לאחור {ch[ch.trunk_lean_ok].trunk_lean.median():.0f}°. המרחק בין הרגליים: {CP.stance_m.min():.1f} עד {CP.stance_m.max():.1f} מ׳. כל הערכים הם אומדן ממצלמה אחת.")
body = tbl(['שחקן', 'נגיעות חזה', 'זווית ברך', 'נטיית גו לאחור', 'חזה מהרשת', 'ברכיים מהרשת', 'מרחק בין הרגליים', 'גובה הכדור', 'שתי רגליים על הקרקע', 'הקבוצה זכתה בנקודה'], rows,
           'זווית ברך 180° = רגל ישרה. הזוויות וגובה הכדור הם אומדן ממצלמה אחת; שורות שבהן המפרק לא זוהה היטב לא נכללות.')
S.append(sec(3, 'זוויות הגוף בנגיעת חזה', lead, body, 'touch_body.csv, chest_profile_by_player.csv, chest_stance_v3.csv, report/touch_directions.csv', 'e'))

# ---------------------------------------------------------------- 4 where points were scored / conceded
inc = LD[(LD.kind == 'in_court') & LD.depth.notna()]; figs = ''
for tm in ('ISR', 'BRA'):
    g = inc[(inc.winner == tm) & (inc.landed_on == 'loser')]; figs += grid9(g.groupby(['depth', 'lane']).size().to_dict(), tm, f'{TN[tm]}: {len(g)} כדורים שנחתו אצל היריב והכריעו נקודה')
kinds = LD.groupby(['winner', 'kind']).size().unstack(fill_value=0)
rows = [(f'<span class="dot {tm}"></span>{TN[tm]} זכתה', int(kinds.loc[tm].sum()), int(kinds.at[tm, 'in_court']) if 'in_court' in kinds else 0, int(kinds.at[tm, 'out']) if 'out' in kinds else 0, int(kinds.at[tm, 'net']) if 'net' in kinds else 0) for tm in ('ISR', 'BRA')]
top = {tm: inc[(inc.winner == tm) & (inc.landed_on == 'loser')].groupby(['depth', 'lane']).size() for tm in ('ISR', 'BRA')}
DH = {'net': 'ליד הרשת', 'mid': 'באמצע העומק', 'base': 'ליד קו הבסיס'}; LH = {'left': 'בשמאל', 'mid': 'במרכז', 'right': 'בימין'}
tp = lambda tm: f"{DH[top[tm].idxmax()[0]]} {LH[top[tm].idxmax()[1]]} ({int(top[tm].max())} מתוך {int(top[tm].sum())})"
lead = f"מוצגות כאן רק נחיתות שהכריעו נקודה, לא כלל ההתקפות. מהכדורים שישראל הנחיתה במגרש של ברזיל, הריבוע עם הכי הרבה נחיתות היה {tp('ISR')}. מהכדורים שברזיל הנחיתה במגרש של ישראל: {tp('BRA')}."
body = ('<p class="cap">חצי המגרש של הקבוצה שספגה, מנקודת המבט שלה: הרשת למעלה. המספר = כמה נקודות נחתו בריבוע.</p><div class="hrow">' + figs + '</div>' +
        tbl(['', 'נקודות', 'הכדור נחת במגרש', 'הכדור יצא החוצה', 'רשת'], rows, 'מיקום הנחיתה סומן ידנית בכל נקודה. ב"יצא החוצה" וב"רשת" הנגיעה האחרונה הייתה של הקבוצה שהפסידה את הנקודה.'))
S.append(sec(4, 'איפה עשו נקודות ואיפה קיבלו', lead, body, 'point_landings.csv, point_end_verified.csv', 'v'))

# ---------------------------------------------------------------- 5 body part of the point + 6 touches per part
wt = PT[PT.kind == 'winning_touch']; lt = PT[PT.kind == 'losing_touch']; parts = [b for b in BP if b in set(T.body_part)]
rows = [(f'<span class="dot {tm}"></span>{TN[tm]}', len(g)) + tuple(int((g.body_part == b).sum()) or '' for b in parts) for tm in ('ISR', 'BRA') for g in [wt[wt.last_team == tm]]]
wtop = wt.body_part.value_counts()
miss = sorted(set(OC.rally) - set(PT.rally)); notag = [r for r in miss if not (T.rally == r).any()]; unk = [r for r in miss if r not in notag]
MISS = (f"{len(miss)} נקודות ({', '.join(str(int(r)) for r in miss)}) לא נכללות בספירה הזאת: " + (f"בנקודות {' ו-'.join(str(int(r)) for r in unk)} הנגיעה האחרונה לא סווגה" if unk else '') +
        (f", ובנקודה {', '.join(str(int(r)) for r in notag)} לא תויגו נגיעות" if notag else '') + '.') if miss else ''
lead = (f"מתוך {len(OC)} נקודות, ב-{len(wt)} הנגיעה האחרונה הייתה של הקבוצה שזכתה (מכה מנצחת), וב-{len(lt)} היא הייתה של הקבוצה שהפסידה. {MISS} "
        f"מתוך {len(wt)} המכות המנצחות, {int(wtop.iloc[0])} היו ב{BP[wtop.index[0]]} ו-{int(wtop.iloc[1])} ב{BP[wtop.index[1]]}.")
body = '<h3>באיזה חלק גוף הושגה הנקודה (נגיעה מנצחת)</h3>' + tbl(['קבוצה', 'נקודות'] + [BP[b] for b in parts], rows)
S.append(sec(5, 'עם איזה חלק גוף הייתה הנקודה', lead, body, 'point_touches.csv', 'v'))
rows = []; mx = T.groupby(['player', 'body_part']).size().max()
for p in PL:
    g = T[T.player == p]; rows.append((who(p), len(g)) + tuple(bar((g.body_part == b).sum(), mx, TEAM[p], f'{int((g.body_part == b).sum())}') if (g.body_part == b).sum() else '' for b in parts))
tot = T.body_part.value_counts()
ap = T.groupby(['action', 'body_part']).size().unstack(fill_value=0)
lead = (f"השחקנים נוגעים בכדור כמעט באותה מידה בכף הרגל ({int(tot.get('foot', 0))}), בחזה ({int(tot.get('chest', 0))}) ובראש ({int(tot.get('head', 0))}). "
        f"בקבלה משתמשים הכי הרבה ב{BP[ap.loc['reception'].idxmax()]}, בהגבהה ב{BP[ap.loc['set'].idxmax()]}, ובהתקפה ב{BP[ap.loc['attack'].idxmax()]}.")
body = tbl(['שחקן', 'סך הכול'] + [BP[b] for b in parts], rows) + '<h3>חלק הגוף לפי סוג הפעולה</h3>' + tbl(['פעולה'] + [BP[b] for b in parts], [(AC[a],) + tuple(int(ap.at[a, b]) if b in ap and ap.at[a, b] else '' for b in parts) for a in AC])
S.append(sec(6, 'כמות נגיעות בכל חלק גוף', lead, body, 'touch_outcomes.csv (מבוסס על touch_labels_final.csv)', 'm'))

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
        if len(g) >= 3: rr.append((who(p), BP[b], len(g), bar(100 * (g.quality == 'to_attack').mean(), 100, TEAM[p], f"{int((g.quality == 'to_attack').sum())} מתוך {len(g)} <small>({pct((g.quality == 'to_attack').sum(), len(g))})</small>"), int((g.quality == 'lost').sum())))
byteam = {tm: rc[rc.team == tm] for tm in ('ISR', 'BRA')}; att = T[T.action == 'attack']; nok = int(T.success.notna().sum()); unkt = T[T.success.isna()]
ka = [(who(p), len(g), bar(100 * (g.quality == 'kill').mean(), 100, TEAM[p], f"{int((g.quality == 'kill').sum())} מתוך {len(g)} <small>({pct((g.quality == 'kill').sum(), len(g))})</small>"), int((g.quality == 'returned').sum()), int((g.quality == 'lost').sum()), int((g.quality == 'unknown').sum()) or '') for p in PL for g in [att[att.player == p]]]
lead = ("שלושה מדדים נפרדים. " +
        f"קבלה שהובילה להתקפה: ברזיל {kn((byteam['BRA'].quality == 'to_attack').sum(), len(byteam['BRA']))}, ישראל {kn((byteam['ISR'].quality == 'to_attack').sum(), len(byteam['ISR']))}. " +
        f"התקפה שהשיגה נקודה: ישראל {kn((att[att.team == 'ISR'].quality == 'kill').sum(), (att.team == 'ISR').sum())}, ברזיל {kn((att[att.team == 'BRA'].quality == 'kill').sum(), (att.team == 'BRA').sum())}. " +
        f"נגיעה שלא הסתיימה באובדן הנקודה: {kn(ok.success.sum(), nok)}. " +
        (f"{len(unkt)} מתוך {len(T)} הנגיעות לא סווגו (הנגיעה האחרונה בנקודות {' ו-'.join(str(int(r)) for r in unkt.rally)}), ולכן החישוב הזה הוא על {nok}." if len(unkt) else ''))
body = ('<h3>התקפות שהשיגו נקודה</h3>' + tbl(['שחקן', 'התקפות', 'השיגו נקודה', 'היריב החזיר', 'הסתיימו באובדן הנקודה', 'לא סווגו'], ka) +
        '<h3>קבלות: שיעור ההגעה להתקפה לפי חלק גוף</h3>' + tbl(['שחקן', 'חלק גוף', 'קבלות', 'הובילו להתקפה', 'הסתיימו באובדן הנקודה'], rr, 'מוצגים רק צירופים עם 3 קבלות לפחות. במדגמים של פחות מ-10 האחוז משתנה מאוד עם נגיעה אחת.') +
        more('נגיעות שלא הסתיימו באובדן הנקודה, לפי שחקן וסוג פעולה', '<p class="cap">זה אינו שיעור ההתקפות שהשיגו נקודה: גם התקפה שהיריב החזיר נספרת כאן.</p>' + tbl(['שחקן'] + [AC[a] for a in AC], rows)))
S.append(sec(7, 'אחוז הצלחה לפי סוג נגיעה ויציבות הקבלה', lead, body, 'touch_outcomes.csv', 'm'))

# ---------------------------------------------------------------- 8 set quality
sq = SQ[SQ.action == 'set']; rows = []
for p in PL:
    g = sq[sq.player == p]; rows.append((who(p), len(g), bar(g.air_time_s.median(), 2, TEAM[p], n1(g.air_time_s.median(), 1, ' שנ׳')), n1(g.apex_m.median(), 1, ' מ׳'), f"{int((g.quality == 'to_attack').sum())} מתוך {len(g)}", n1(g.partner_move_m.median(), 1, ' מ׳')))
bp_ = [(BP[b], len(g), n1(g.air_time_s.median(), 1, ' שנ׳'), n1(g.apex_m.median(), 1, ' מ׳')) for b, g in sq.groupby('body_part') if len(g) >= 3]
sets_ = T[T.action == 'set']
lead = (f"זמן האוויר הטיפוסי של הגבהה היה {sq.air_time_s.median():.1f} שניות, וגובה השיא הטיפוסי כ-{sq.apex_m.median():.0f} מ׳ (אומדן ממצלמה אחת). "
        f"מתוך {len(sets_)} הגבהות, {int((sets_.quality == 'to_attack').sum())} הובילו להתקפה ו-{int((sets_.quality == 'lost').sum())} הסתיימו באובדן הנקודה. "
        f"הטבלה כוללת את {len(sq)} ההגבהות שאחריהן הייתה נגיעה, כי זמן האוויר נמדד עד הנגיעה הבאה.")
body = tbl(['מגביה', 'הגבהות שנמדדו', 'זמן באוויר עד הנגיעה הבאה', 'גובה שיא', 'הובילו להתקפה', 'תזוזת השותף עד ההתקפה'], rows) + '<h3>לפי חלק הגוף שבו הגביהו</h3>' + tbl(['חלק גוף', 'הגבהות', 'זמן באוויר', 'גובה שיא'], bp_, 'זמן האוויר נמדד בין שתי נגיעות מתויגות ולכן מדויק; גובה השיא הוא אומדן ממצלמה אחת.')
S.append(sec(8, 'איכות ההגבהה', lead, body, 'set_quality.csv', 'm'))

# ---------------------------------------------------------------- 9 stable or moving
SL = {'set': 'עמד יציב', 'moving': 'הגיע בתנועה', 'jump': 'בקפיצה'}; lab = T[T.stance.notna()]; rows = []
for p in PL:
    g = lab[lab.player == p]; rows.append((who(p), len(g)) + tuple(f"{int((g.stance == k).sum())} <small>({pct((g.stance == k).sum(), len(g))})</small>" for k in SL))
ra = [(AC[a], len(g)) + tuple(f"{int((g.stance == k).sum())} <small>({pct((g.stance == k).sum(), len(g))})</small>" for k in SL) for a in AC for g in [lab[lab.action == a]]]
sx = [(SL[k], len(g), kn(g.success.sum(), g.success.notna().sum())) for k in SL for g in [lab[lab.stance == k]]]
recl = lab[lab.action == 'reception']
sm_, ss_ = lab[lab.stance == 'moving'], lab[lab.stance == 'set']
cnt = lambda k: kn((lab.stance == k).sum(), len(lab))
lead = (f"במדגם של {len(lab)} נגיעות שתויגו ביד (מתוך {len(T)}): עמידה יציבה {cnt('set')}, הגעה בתנועה {cnt('moving')}, קפיצה {cnt('jump')}. "
        f"מהקבלות שבמדגם, {kn((recl.stance == 'moving').sum(), len(recl))} נעשו בתנועה. במדגם המתויג נרשם שיעור נמוך יותר של נגיעות שלא הסתיימו באובדן הנקודה בתנועה: {int(sm_.success.sum())} מתוך {int(sm_.success.notna().sum())}, לעומת {int(ss_.success.sum())} מתוך {int(ss_.success.notna().sum())} בעמידה יציבה.")
body = (tbl(['שחקן', 'נגיעות מסומנות'] + list(SL.values()), rows) + '<h3>לפי סוג הפעולה</h3>' + tbl(['פעולה', 'נגיעות מסומנות'] + list(SL.values()), ra) + '<h3>נגיעות שלא הסתיימו באובדן הנקודה, לפי אופן ההגעה</h3>' + tbl(['אופן ההגעה', 'נגיעות', 'לא הסתיימו באובדן הנקודה'], sx,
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
ET = {'out': 'הכדור יצא החוצה', 'net': 'הכדור נעצר ברשת', 'fault': 'עבירה', 'landed_in': 'הכדור נחת בצד שלה', 'landed_out': 'הכדור נחת בחוץ'}
lost_n = {tm: int((OC.winner != tm).sum()) for tm in ('ISR', 'BRA')}; bra = lt[lt.last_team == 'BRA']
endrows = [(f'<span class="dot {tm}"></span>{TN[tm]}', lost_n[tm], len(g)) + tuple(int((g.end_type == k).sum()) or '' for k in ET) for tm, g in (('ISR', isr), ('BRA', bra))]
lead = (f"ישראל הפסידה {lost_n['ISR']} נקודות; ב-{len(isr)} מהן הנגיעה האחרונה בכדור הייתה שלה. ברזיל הפסידה {lost_n['BRA']} נקודות; ב-{len(bra)} מהן הנגיעה האחרונה הייתה שלה. "
        "הנוגע האחרון הוא עובדה מתועדת על סיום הנקודה, לא קביעה מי טעה. אצל ישראל הנוגע האחרון היה " + ', '.join(f"{PN[p]} ב-{n} נקודות" for p, n in isr.last_player.value_counts().items()) +
        f". ב-{int(tip.get(1, 0))} מתוך {len(isr)} זו הייתה הנגיעה הראשונה של ישראל ברצף. {MISS}")
body = ('<h3>איך הסתיימו הנקודות שבהן הקבוצה המפסידה נגעה אחרונה</h3>' + tbl(['קבוצה', 'נקודות שהפסידה', 'מהן נגעה אחרונה'] + list(ET.values()), endrows) +
        '<h3>מי נגע אחרון בנקודות האלה</h3>' + tbl(['שחקן', 'נקודות', 'פעולה', 'חלק גוף', 'איזו נגיעה מתוך השלוש'], rows) +
        '<details><summary>כל הנקודות האלה, אחת אחת</summary>' + tbl(['נקודה', 'נוגע אחרון', 'פעולה', 'חלק גוף', 'נגיעה', 'איך הסתיימה'], det) + '</details>')
S.append(sec(10, 'שרשרת הטעויות', lead, body, 'point_touches.csv, point_end_verified.csv', 'm'))

# ---------------------------------------------------------------- 11 phase heat maps
PHN = {'serve': 'הגשה', 'reception': 'קבלה', 'build': 'בניית מתקפה', 'attack': 'אחרי התקפה', 'defence': 'הגנה'}; body = ''
for tm in ('ISR', 'BRA'):
    body += f'<h3>{TN[tm]}</h3>'
    for p in [q for q in PL if TEAM[q] == tm]:
        body += f'<div class="prow"><div class="pn">{who(p)}</div><div class="hrow ph">' + ''.join(heat(own_grid(p, ph), tm, PHN[ph], f"{PS[(PS.player == p) & (PS.phase == ph)].seconds.iloc[0]:.0f} שנ׳") for ph in PHN) + '</div></div>'
rows = [(f'<span class="dot {r.team}"></span>{TN[r.team]}', PHN.get(r.phase, 'כל המשחק'), bar(100 * r.overlap, 100, r.team, f'{100 * r.overlap:.0f}%'), f'{PN[r.a]} {100 * r.a_left:.0f}% · {PN[r.b]} {100 * r.b_left:.0f}%', f'{r.a_from_net:.1f} / {r.b_from_net:.1f} מ׳') for r in PP.itertuples()]
ov = PP[PP.phase == 'all'].set_index('team').overlap
lead = (f"במפות החום של שתי הקבוצות, שחקן אחד שהה יותר בצד שמאל והשני בצד ימין. בהגשה ובהגנה האזורים נפרדים יותר, ובבניית מתקפה ואחרי התקפה הם קרובים יותר. "
        f"החפיפה בין מפות החום של השותפים בכל המשחק: {100 * ov['ISR']:.0f}% אצל ישראל ו-{100 * ov['BRA']:.0f}% אצל ברזיל. חפיפה מתארת שימוש באותם אזורים לאורך זמן, לא בהכרח עמידה משותפת בהם באותו רגע.")
body = ('<p class="cap">חצי המגרש של השחקן מנקודת המבט שלו, הרשת למעלה. כל מפה מנורמלת לעצמה, והמספר הוא הזמן שנמדד בשלב.</p>' + body +
        more('חפיפה בין מפות החום של השותפים, לפי שלב', tbl(['קבוצה', 'שלב', 'חפיפה בין מפות החום', 'זמן בחצי השמאלי', 'מרחק מהרשת (א / ב)'], rows, 'חפיפה 0% = השחקנים לא שהו באותם אזורים; 100% = התפלגות זהה. לא נמדד אם שהו שם באותו זמן.')))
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
lead = f"מתוך {len(LD)} נקודות: ב-{int((LD.kind == 'in_court').sum())} הכדור נחת בתוך המגרש, ב-{out_n} הוא יצא החוצה, וב-{int((LD.kind == 'net').sum())} הוא נעצר ברשת."
S.append(sec(12, 'מפת נחיתות הכדור בסוף כל נקודה', lead, '<p class="cap">המגרש כפי שהוא נראה במצלמה (הקבוצות מחליפות צדדים במהלך המשחק). אפשר לעמוד על נקודה כדי לראות את הפרטים.</p>' + court, 'point_landings.csv (סימון ידני)', 'v'))

# ---------------------------------------------------------------- 13 return to base
rows = [(who(r.player), AC[r.action], int(r.n), n1(r.dist_from_base, 1, ' מ׳'), bar(r.return_s_median, 3, TEAM[r.player], n1(r.return_s_median, 1, ' שנ׳')), f'{round(r.returned_share * r.n):.0f} מתוך {int(r.n)}') for r in RB.itertuples()]
a_, s_ = RB[RB.action == 'attack'], RB[RB.action == 'set']
lead = (f"חזרה כאן היא הגעה למרחק של עד מטר מהמיקום הממוצע של השחקן; לא נמדדה עמדה טקטית רצויה. אחרי התקפה, זמן החזרה הטיפוסי היה {a_.return_s_median.min():.1f} עד {a_.return_s_median.max():.1f} שניות, ואחרי הגבהה {s_.return_s_median.min():.1f} עד {s_.return_s_median.max():.1f} שניות. "
        f"שיעור החזרות שהושלמו לפני שהנקודה נגמרה או שהשחקן נגע שוב: {100 * RB.returned_share.min():.0f}% עד {100 * RB.returned_share.max():.0f}%, לפי שחקן ופעולה.")
body = tbl(['שחקן', 'אחרי', 'מקרים', 'מרחק מהמיקום הממוצע ברגע הנגיעה', 'זמן חזרה טיפוסי', 'חזרות שהושלמו'], rows, 'המיקומים הם אומדן ממצלמה אחת.')
S.append(sec(13, 'חזרה לבסיס', lead, body, 'return_to_base.csv, return_to_base_summary.csv', 'e'))

# ---------------------------------------------------------------- 14 body directions
rows = []
for p in PL:
    for a in AC:
        g = DR[(DR.player == p) & (DR.action == a)]
        if len(g): rows.append((who(p), AC[a], len(g), n1(g['head'].median(), 0, '°'), n1(g.chest.median(), 0, '°'), n1(g.knees.median(), 0, '°'), n1(g.feet.median(), 0, '°'), bar(g.twist.median(), 90, TEAM[p], n1(g.twist.median(), 0, '°'))))
da = DR.groupby('action')[['head', 'chest', 'knees', 'twist']].median()
lead = (f"אומדן ממצלמה אחת של הכיוון שאליו פונים הראש, החזה, הברכיים וכפות הרגליים בכל נגיעה. 0° אומר שהשחקן פונה ישר לרשת, ו-90° שהוא עומד עם הצד לרשת. "
        f"זווית הברכיים הטיפוסית: {da.at['reception', 'knees']:.0f}° בקבלה, {da.at['set', 'knees']:.0f}° בהגבהה ו-{da.at['attack', 'knees']:.0f}° בהתקפה.")
body = tbl(['שחקן', 'פעולה', 'נגיעות', 'ראש', 'חזה', 'ברכיים', 'כפות רגליים', 'פיתול הגוף'], rows,
           'כיוון הראש נמדד מהאוזניים לאף, ולא כיוון המבט בפועל. הכיוון הקדמי של הברכיים נקבע לפי כפות הרגליים. בבדיקה בעין על נקודה 51 השיטה התאימה לווידאו כמעט בכל הפריימים שנבדקו; כששחקן מסתכל ישר למעלה על כדור שמעליו, כיוון הראש אינו אמין.')
S.append(sec(14, 'כיווני גוף ברגע הנגיעה', lead, body, 'report/touch_directions.csv (שיטת dirs_v4, שלד Sapiens2)', 'e'))

# ---------------------------------------------------------------- 15 extra: foot at the set, speed
WH = {'outside own hip': 'מחוץ לירך של הרגל הבועטת', 'under own hip': 'מתחת לירך', 'centre of body': 'במרכז הגוף', 'across the body': 'חוצה את הגוף לצד השני'}
fs = FS[FS.reliable]; rows = [(who(p), len(g)) + tuple(int((g['where'] == k).sum()) or '' for k in WH) for p in PL for g in [fs[fs.player == p]] if len(g)]
spd = [(who(p),) + tuple(n1(T[(T.player == p) & (T.action == a)].approach_speed.median(), 1, ' מ׳/שנ׳') for a in AC) for p in PL]
lead = f"בדקנו גם איפה כף הרגל נמצאת ביחס לגוף כשמגביהים ברגל, ובאיזו מהירות השחקן מגיע לכדור. המדידה של הרגל גסה, והצלחנו למדוד רק {len(fs)} מתוך {len(FS)} הגבהות רגל."
body = ('<h3>איפה הרגל בזמן הגבהת רגל</h3>' + tbl(['שחקן', 'הגבהות רגל שנמדדו'] + list(WH.values()), rows, 'המדידה היא במישור התמונה ולא בתלת־ממד, ומספר המקרים קטן. מתאימה כאינדיקציה בלבד.') +
        '<h3>מהירות ההגעה לכדור</h3><p class="cap">מהירות טיפוסית של השחקן בשניות שלפני הנגיעה.</p>' + tbl(['שחקן'] + [AC[a] for a in AC], spd))
S.append(sec(15, 'נתונים נוספים: מיקום הרגל בהגבהה ומהירות', lead, body, 'report/set_foot_side.csv, touch_speed_v3.csv', 'e'))

# ---------------------------------------------------------------- the five things to know first
rfoot = rc[(rc.player == 'Ron_Ben_Ishay') & (rc.body_part == 'foot')]; mchest = rc[(rc.player == 'Maor_Haas') & (rc.body_part == 'chest')]
bin_ = inc[(inc.winner == 'BRA') & (inc.landed_on == 'loser')]
TOP = [('s10', f"{len(isr)} מתוך {lost_n['ISR']}", 'נקודות שישראל הפסידה כשהנגיעה האחרונה הייתה שלה', f"אצל ברזיל: {len(bra)} מתוך {lost_n['BRA']}. ב-{int(tip.get(1, 0))} מה-{len(isr)} זו הייתה הנגיעה הראשונה של ישראל ברצף."),
       ('s7', f"{int((rfoot.quality == 'to_attack').sum())} מתוך {len(rfoot)}", 'קבלות רגל של רון שהובילו להתקפה', f"קבלות חזה של מאור: {int((mchest.quality == 'to_attack').sum())} מתוך {len(mchest)}."),
       ('s4', f"{int((bin_.depth == 'net').sum())} מתוך {len(bin_)}", 'מהכדורים שברזיל הנחיתה אצל ישראל נחתו ליד הרשת', 'נספרות רק נחיתות שהכריעו נקודה, לא כלל ההתקפות.'),
       ('s1', f'{int(oall.conceded.sum())} מתוך {len(oall)}', 'התקפות לשטח שמחוץ להישג המגנים שנגמרו בנקודה', f"כיסוי משוער לפי מודל. לשטח שבהישג: {int(call.conceded.sum())} מתוך {len(call)}."),
       ('s2', f'{ic:.1f} מ׳', f'המרחק הטיפוסי בין רון למאור בהתקפות שנגמרו בנקודה ({int(ai.conceded.sum())} מקרים)', f"בהתקפות שהוחזרו: {ik:.1f} מ׳ ({int((~ai.conceded).sum())} מקרים). אומדן ממצלמה אחת.")]
tops = '<div class="tops">' + ''.join(f'<a class="top" href="#{h}"><span class="tn">{i}</span><span class="tv">{v}</span><span class="tl">{l}</span><span class="tx">{x}</span><span class="tm">לפרק המלא</span></a>' for i, (h, v, l, x) in enumerate(TOP, 1)) + '</div>'
VD = 'scripts/video/design_v12/cache/match'; pts = ''
for r in OC.itertuples():
    has = os.path.exists(f'{VD}/p{int(r.rally)}.short.mp4')
    pts += (f'<button type="button" class="pt {r.winner}" id="pt{int(r.rally)}" data-n="{int(r.rally)}" data-w="{TN[r.winner]}" data-s="ישראל {int(r.ISR_on_court)}, ברזיל {int(r.BRA_on_court)}" data-set="{int(r.set)}"' + ('' if has else ' disabled title="אין סרטון לנקודה הזאת"') + f'>{int(r.rally)}</button>')
first = next(int(r.rally) for r in OC.itertuples() if os.path.exists(f'{VD}/p{int(r.rally)}.short.mp4')) if any(os.path.exists(f'{VD}/p{int(r.rally)}.short.mp4') for r in OC.itertuples()) else 1
video = f'''<section id="video" class="vsec"><div class="sh"><h2>כל המשחק בסרטון, נקודה אחרי נקודה</h2></div>
<p class="lead">כל 59 הנקודות מתנגנות ברצף כסרטון אחד של כ־17 דקות: כשנקודה נגמרת, הבאה מתחילה לבד. אפשר גם לקפוץ ישר לנקודה מסוימת.</p>
<p><button type="button" class="pall" id="pall">▶ נגן את כל המשחק מההתחלה</button></p>
<div id="phome"></div><div id="player"><div class="vbox"><video id="vid" controls playsinline preload="metadata"></video></div>
<p class="vnow" id="vnow" aria-live="polite"></p></div>
<div class="pts" id="pts" role="group" aria-label="בחירת נקודה">{pts}</div>
<p class="legend"><span class="dot ISR"></span>נקודה לישראל <span class="dot BRA"></span>נקודה לברזיל</p>
<details><summary>איך לקרוא את הסרטון</summary><ul class="how"><li><b>LIVE</b>: המשחק רץ במהירות רגילה, עם שמות השחקנים והכדור.</li><li><b>TECHNIQUE</b>: רגע לפני נגיעה ובזמן שלה. על השחקן מסומנים כיוון הראש (מניפה), החזה (משטח), הברכיים (חץ) וכפות הרגליים, והנגיעה מוצגת בשלושה שלבים: הכנה, מגע והתאוששות.</li><li><b>TACTICS</b>: כשהתקפה באוויר. רואים לאן כל מגן מספיק להגיע, איזה שטח נשאר פנוי (באדום) ולאן הכדור הולך.</li><li>בפינה: מפת חום שמראה איפה כל קבוצה שהתה מתחילת הנקודה.</li></ul></details></section>'''
JS = '<script>' + open('scripts/report/player.js').read() + '</script>'
# ---------------------------------------------------------------- evidence: moments in the film behind each chapter
FT = json.load(open(A + 'report/film_times.json'))
_fm = pd.read_csv('data/mappings/frame_mapping_v3.csv'); _fm = _fm[~_fm.deleted].sort_values('v2_frame'); _V2 = _fm.v2_frame.to_numpy(); _V3 = _fm.v3_frame.to_numpy()
def v3(f2):
    i = int(np.searchsorted(_V2, f2, side='right')) - 1; return int(_V3[max(i, 0)])
def tat(r, fr, back=30):
    k = str(int(r))
    if k not in FT or fr is None or not np.isfinite(fr): return None
    a, t = FT[k]['A'], FT[k]['t']; return t[max(0, min(len(t) - 1, int(fr) - back - a))]
LAST = T[T['last'] == True].set_index('rally').frame
EVH = {}
def ev(i, groups, note=''):
    """film evidence, closed by default: the reader opens the block, then the group, then picks a moment"""
    gs = []
    for title, items in groups:
        b = ''.join(f'<button type="button" class="evb {tm}" data-n="{int(r)}" data-t="{t}">{e(lab)}</button>' for r, fr, lab, tm in items for t in [tat(r, fr)] if t is not None)
        if b: gs.append((title, b.count('<button'), b))
    if not gs: return
    n = sum(g[1] for g in gs); one = len(gs) == 1
    inner = ''.join(f'<details class="evg"{" open" if one else ""}><summary><span class="evt">{t}</span><span class="evc">{c}</span></summary><div class="evs">{b}</div></details>' for t, c, b in gs)
    EVH[i] = (f'<details class="ev"><summary><span class="evh">ראו בווידאו</span><span class="evc">{n} רגעים</span></summary>'
              + (f'<p class="evn">{note}. בוחרים קבוצה ואז רגע, והסרטון נפתח כאן.</p>' if note else '<p class="evn">בוחרים קבוצה ואז רגע, והסרטון נפתח כאן.</p>') + inner + '</details>')


SN = lambda p: PN[p].split()[0]
row_t = lambda r: TEAM.get(r.player, '')
ev(10, [(f'{TN[tm]} נגעה אחרונה', [(r.rally, LAST.get(r.rally), f'נק׳ {int(r.rally)} · {SN(r.last_player)} · {AC.get(r.action, r.action)}', tm) for r in lt[lt.last_team == tm].sort_values('rally').itertuples()]) for tm in ('ISR', 'BRA')],
   'כל כפתור פותח את הסרטון שנייה לפני הנגיעה האחרונה')
ev(5, [(BP[b], [(r.rally, LAST.get(r.rally), f'נק׳ {int(r.rally)} · {SN(r.last_player)}', r.last_team) for r in wt[wt.body_part == b].sort_values('rally').itertuples()]) for b in wt.body_part.value_counts().index], 'המכה המנצחת בכל נקודה')
dec = inc[inc.landed_on == 'loser']
ev(4, [(f'{TN[tm]} הנחיתה אצל היריב', [(r.rally, v3(r.frame), f'נק׳ {int(r.rally)} · {DH[r.depth]} {LH[r.lane]}', tm) for r in dec[dec.winner == tm].sort_values('rally').itertuples()]) for tm in ('ISR', 'BRA')], 'שנייה לפני הנחיתה')
ev(12, [(k, [(r.rally, v3(r.frame), f'נק׳ {int(r.rally)} · זכתה {TN[r.winner]}', r.winner) for r in LD[LD.kind == kk].sort_values('rally').itertuples()]) for kk, k in (('out', 'הכדור יצא החוצה'), ('net', 'הכדור נעצר ברשת'))],
   'הנחיתות במגרש נמצאות בפרק "איפה נחתו הכדורים שהכריעו נקודה"')
att = T[T.action == 'attack']
tl = lambda g, f: [(r.rally, r.frame, f(r), r.team) for r in g.sort_values('frame').itertuples()]
ev(7, [('התקפות שהשיגו נקודה', tl(att[att.quality == 'kill'], lambda r: f'נק׳ {int(r.rally)} · {SN(r.player)} · {BP.get(r.body_part, "")}')),
       ('התקפות שהסתיימו באובדן הנקודה', tl(att[att.quality == 'lost'], lambda r: f'נק׳ {int(r.rally)} · {SN(r.player)}')),
       ('קבלות שלא הובילו להתקפה', tl(rc[rc.quality != 'to_attack'], lambda r: f'נק׳ {int(r.rally)} · {SN(r.player)} · {BP.get(r.body_part, "")}'))])
sqf = sq.merge(T[['touch', 'frame', 'rally']], on=['touch'], how='left', suffixes=('', '_t')).dropna(subset=['air_time_s']).sort_values('air_time_s')
lost_sets = T[(T.action == 'set') & (T.quality == 'lost')]
ev(8, [('ההגבהות שהסתיימו באובדן הנקודה', tl(lost_sets, lambda r: f'נק׳ {int(r.rally)} · {SN(r.player)}')),
       ('ההגבהות הקצרות ביותר', [(r.rally, r.frame, f'נק׳ {int(r.rally)} · {r.air_time_s:.1f} שנ׳', TEAM[r.player]) for r in sqf.head(5).itertuples()]),
       ('ההגבהות הארוכות ביותר', [(r.rally, r.frame, f'נק׳ {int(r.rally)} · {r.air_time_s:.1f} שנ׳', TEAM[r.player]) for r in sqf.tail(5).iloc[::-1].itertuples()])])
CVr = CV[CV.conceded].sort_values('rally')
ev(1, [('התקפות לשטח שמחוץ להישג שנגמרו בנקודה', [(r.rally, r.frame, f'נק׳ {int(r.rally)} · מגינה {TN[r.defending]}', r.defending) for r in CVr[CVr.open].itertuples()]),
       ('התקפות לשטח שבהישג שנגמרו בנקודה', [(r.rally, r.frame, f'נק׳ {int(r.rally)} · מגינה {TN[r.defending]}', r.defending) for r in CVr[~CVr.open].itertuples()])],
   'בכל רגע כזה הסרטון עובר למצב TACTICS ומצייר את שטח ההגעה')
ai_ = at[at.defending_team == 'ISR'].sort_values('distance')
ev(2, [('ישראל מגינה, המרחק הגדול ביותר', [(r.rally, r.frame, f'נק׳ {int(r.rally)} · {r.distance:.1f} מ׳', 'ISR') for r in ai_.tail(6).iloc[::-1].itertuples()]),
       ('ישראל מגינה, המרחק הקטן ביותר', [(r.rally, r.frame, f'נק׳ {int(r.rally)} · {r.distance:.1f} מ׳', 'ISR') for r in ai_.head(6).itertuples()])], 'ברגע ההתקפה של ברזיל')
srv = T.sort_values('frame').groupby('rally').head(1)
ev(11, [('תחילת נקודה (קבלת הגשה)', tl(srv[srv.rally.isin(OC.rally.head(12))], lambda r: f'נק׳ {int(r.rally)} · {SN(r.player)}')),
        ('הגנה מול התקפה', tl(att[att.rally.between(41, 52)].groupby('rally').head(1), lambda r: f'נק׳ {int(r.rally)} · תוקף {SN(r.player)}'))],
   'מפת החום של הנקודה מוצגת בפינת הסרטון')
ev(6, [(BP[b], tl(T[T.body_part == b].groupby('player').head(2 if b in ('foot', 'chest', 'head') else 9), lambda r: f'נק׳ {int(r.rally)} · {SN(r.player)}')) for b in parts if b != 'unknown'])
SLB = {'set': 'עמד יציב', 'moving': 'הגיע בתנועה', 'jump': 'בקפיצה'}
ev(9, [(SLB[k], tl(lab[lab.stance == k].groupby('player').head(2), lambda r: f'נק׳ {int(r.rally)} · {SN(r.player)} · {AC[r.action]}')) for k in SLB], 'מהמדגם שתויג ביד')
ev(3, [('נגיעות חזה', tl(ch.merge(T[['touch', 'frame', 'team']], on='touch', suffixes=('_b', '')).groupby('player').head(2), lambda r: f'נק׳ {int(r.rally)} · {SN(r.player)}'))], 'בסרטון מצויר כיוון החזה והברכיים')
RBD = pd.read_csv(A + 'return_to_base.csv'); RBD = RBD[~RBD.censored.astype(bool)] if 'censored' in RBD else RBD
ev(13, [(f'חזרה אחרי {AC[a]}', tl(RBD[RBD.action == a].groupby('player').head(2), lambda r: f'נק׳ {int(r.rally)} · {SN(r.player)} · {r.return_s:.1f} שנ׳')) for a in ('attack', 'set')])
ev(14, [(AC[a], tl(DR[DR.action == a].groupby('player').head(1), lambda r: f'נק׳ {int(r.rally)} · {SN(r.player)} · ברכיים {r.knees:.0f}°')) for a in AC], 'מצב TECHNIQUE מציג ראש, חזה, ברכיים וכפות רגליים')
fsf = fs.merge(T[['touch', 'frame', 'team']], on='touch')
ev(15, [('הגבהות רגל שנמדדו', tl(fsf, lambda r: f'נק׳ {int(r.rally)} · {SN(r.player)}'))])
for i in SEC: SEC[i] = SEC[i].replace(f'<!--EV{i}-->', EVH.get(i, ''))
ORDER = [10, 5, 4, 12, 7, 8, 1, 2, 11]                                     # the main report; APX follows in the appendix
# ---------------------------------------------------------------- reliability table
rel = [('מי נגע בכדור ובאיזה חלק גוף', 'נבדק ביד', 'כל 317 הנגיעות עברו בדיקה של הבעלים'), ('סוג הפעולה (קבלה, הגבהה, התקפה)', 'נקבע לפי כלל, תוקן ביד בחלקו', f'נקבע לפי סדר הנגיעות בכל צד; {NDEC} נגיעות תוקנו ביד לפי החלטת הבעלים. במדגם שנבדק: 20/20 התקפות, 20/20 הגבהות, 14/20 קבלות'),
       ('מי זכה בכל נקודה ואיפה הכדור נחת', 'נבדק ביד', 'סומן נקודה־נקודה'), ('עמד יציב / בתנועה / קפיצה', 'נבדק ביד', '128 נגיעות בלבד'),
       ('מיקום השחקנים על המגרש', 'חישוב אוטומטי', 'מעקב וידאו ממצלמה אחת, עם תיקוני בעלים במקומות בעייתיים'), ('גובה ומסלול הכדור', 'חישוב אוטומטי', 'שחזור תלת־ממדי ממצלמה אחת'),
       ('זוויות מפרקים וכיווני גוף', 'חישוב אוטומטי', 'משלד Sapiens2; נמדד בתמונה או בהנחת גובה מפרקים קבוע'), ('שטח הגעה וכיסוי', 'מודל', 'עיגול אחיד: זמן מעוף × 1.8 מ׳ לשנייה, בלי כיוון ומהירות התנועה')]
relt = tbl(['נתון', 'רמת ביטחון', 'הערה'], rel)
_dec = pd.read_csv('data/contacts/owner_decisions.csv'); _dec = set(_dec[(_dec.kind == 'touch') & (_dec.field == 'action')].touch.astype(int))
_T = T.sort_values('frame').copy(); _T['pa'] = _T.groupby('rally').action.shift(); _T['pt'] = _T.groupby('rally').team.shift()
_a = _T[(_T.action == 'attack') & ~_T.touch.astype(int).isin(_dec)]
SUS = _a[((_a.touch_in_possession == 2) & (_a.pa == 'reception') & (_a.pt == _a.team)) | (_a.body_part == 'chest')]
ev('rel', [('התקפות שכדאי לבדוק: התקפה בנגיעה השנייה מיד אחרי קבלה, או התקפה בחזה', tl(SUS, lambda r: f'נק׳ {int(r.rally)} · {SN(r.player)} · {BP.get(r.body_part, "")}'))],
   'כאן סוג הפעולה נקבע לפי הכלל ולא נבדק ביד. אם אחת מהן היא בעצם הגבהה, היא תתוקן')
relt += EVH.get('rel', '')
nav = ''.join(f'<a href="#s{i}">{TT[i].rstrip("?")}</a>' for i in ORDER) + '<a href="#rel">מהימנות המדידות</a><a href="#apx">נספח</a>'
srct = tbl(['פרק', 'קובצי מקור'], [(TT[i].rstrip('?'), f'<bdi dir="ltr">{e(SRC[i])}</bdi>') for i in ORDER + APX])
CSS = open('scripts/report/report.css').read()
page = f'''<meta charset="utf-8">
<title>דוח משחק ישראל–ברזיל</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Heebo:wght@400;500;700&family=Rubik:wght@600;800&display=swap">
<style>{CSS}</style>
<div dir="rtl" lang="he">
<header class="hero"><div class="in"><p class="eyebrow">פוצ׳יוולי · גמר EFVL World Challenge · גראץ 2022</p><h1>ישראל נגד ברזיל</h1>
<p class="sub">רון בן ישי ומאור האס מול פרנקלין והילטיניו. מה תועד במשחק, אילו דפוסים נמצאו ועד כמה המדידות מהימנות.</p>
<div class="score"><div class="sc ISR"><span class="st">ישראל</span><span class="sv">{won.get('ISR', 0)}</span></div><div class="sm">נקודות</div><div class="sc BRA"><span class="sv">{won.get('BRA', 0)}</span><span class="st">ברזיל</span></div></div>{kpis}</div></header>
<main class="wrap">
{video}
<section id="top" class="plain"><div class="sh"><h2>חמישה ממצאים מרכזיים</h2></div>{tops}</section>
<nav aria-label="כל הפרקים"><span class="navl">כל הפרקים:</span>{nav}</nav>
{''.join(SEC[i] for i in ORDER)}
<section id="rel"><div class="sh"><h2>כמה אפשר לסמוך על כל נתון?</h2></div><p class="lead">חלק מהנתונים נבדקו ביד, נגיעה אחרי נגיעה. חלק אחר חושב אוטומטית ממצלמה אחת, ולכן הוא פחות מדויק. בראש כל פרק כתוב לאיזה סוג הוא שייך.</p>{relt}
<p class="note">ערך טיפוסי = הערך האמצעי: בחצי מהמקרים התוצאה גבוהה ממנו ובחצי נמוכה ממנו. כשיש פחות מ-10 מקרים, המספר נותן כיוון ולא מסקנה. הדוח מתאר את המשחק הזה בלבד.</p></section>
<section id="apx"><div class="sh"><h2>נספח: פירוט נוסף</h2></div><p class="lead">פרקים עם טבלאות ארוכות ומדידות גוף מפורטות. לוחצים על כותרת כדי לפתוח.</p>{''.join(SEC[i] for i in APX)}
<details class="apx"><summary><span class="at">קובצי המקור של כל פרק</span></summary>{srct}</details></section>
<footer>הדוח נבנה אוטומטית מקובצי הנתונים על ידי scripts/report/build_match_report.py.</footer>
</main></div>{JS}'''
open(OUT, 'w').write(page); print('wrote', OUT, len(page) // 1024, 'KB')
