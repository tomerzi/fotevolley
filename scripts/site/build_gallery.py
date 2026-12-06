"""Gallery of every image in the project (and the full analysis video), grouped by the role it played.

Writes coach_analysis/gallery_he.html, plus coach_analysis/gallery_assets/ (video parts, image bundles; not committed). Image paths in the page are repo-relative: publish with the repo root as root.
usage: python scripts/site/build_gallery.py
"""
import glob
import html
import json
import os
import re
import base64
import subprocess

import pandas as pd
from PIL import Image

OUT = 'coach_analysis/gallery_he.html'
HE = {'Franklin': 'פרנקלין', 'Hiltinho': 'הילטיניו', 'Maor_Haas': 'מאור האס', 'Ron_Ben_Ishay': 'רון בן ישי',
      'ISR': 'ישראל', 'BRA': 'ברזיל'}
PART = {'chest': 'חזה', 'foot': 'רגל', 'head': 'ראש', 'knee': 'ברך', 'shin': 'שוק', 'shoulder': 'כתף', 'unknown': 'לא ידוע'}
ACT = {'reception': 'קבלה', 'set': 'הגבהה', 'attack': 'התקפה', 'serve': 'הגשה'}
END = {'landed_in': 'נחת בפנים', 'out': 'אאוט', 'landed_out': 'נחת בחוץ', 'net': 'רשת', 'fault': 'עבירה', 'excluded': 'לא צולם'}
num = lambda p: int(re.findall(r'(\d+)\.\w+$', p)[0])

t = pd.read_csv('coach_analysis/recomputed_2026-11-24/touches.csv').set_index('touch')
pe = pd.read_csv('data/points/point_end_verified.csv').set_index('point')
cp = pd.read_csv('data/analysis/chest_profile.csv')
cp_by_v2 = {int(r.v2_frame): r for r in cp.itertuples()}


def touch_cap(p):
    k = num(p)
    if k not in t.index:
        return f'נגיעה {k}'
    r = t.loc[k]
    return f'נגיעה {k} · {HE.get(r.player, r.player)} · {PART.get(r.body_part, r.body_part)} · {ACT.get(r.action, r.action)} · ראלי {int(r.rally)}'


def point_cap(p):
    k = num(p)
    if k not in pe.index:
        return f'נקודה {k}'
    r = pe.loc[k]
    return f'נקודה {k} · {HE.get(r.winner, r.winner)} זכתה · {END.get(r.end_type, r.end_type)}'


def chest_cap(p):
    k = num(p)
    r = cp_by_v2.get(k)
    return f'נגיעת חזה · {HE.get(r.player, r.player)} · פריים {k}' if r is not None else f'נגיעת חזה · פריים {k}'


def gap_cap(p):
    m = re.findall(r'gap_(\d+)_(\d+)', p)[0]
    return f'ראלי {int(m[0])} · פריים {m[1]}'


GROUPS = [
    ('evidence-touches', 'ראיות לכל נגיעה', 'coach_analysis/evidence/touches/*.jpg', touch_cap,
     'פריים המגע של כל אחת מ־317 הנגיעות במשחק, עם זום על השחקן והשלד שלו, ובפאנל כל מה שנמדד באותה נגיעה. אלה התמונות שנפתחות מכל מספר בדוח הסיכום.'),
    ('evidence-points', 'ראיות לכל נקודה', 'coach_analysis/evidence/points/*.jpg', point_cap,
     'הרגע שבו כל אחת מ־60 הנקודות הוכרעה: מקום הנחיתה (X אדום), מי נגע אחרון, והמרחק בין שחקני הקבוצה שהפסידה.'),
    ('maps', 'מפות חום וגרפים', ['data/analysis/phase_heatmaps.png', 'data/analysis/coverage_heatmaps_v3.png',
                                 'video/analysis/line_distances_by_rally.png', 'video/analysis/line_distances_0_749.png',
                                 'video/analysis/reaction_times_0_749.png', 'video/analysis/pace_reaction_0_749.png'],
     lambda p: {'phase_heatmaps.png': 'מפות חום לפי שלב במהלך', 'coverage_heatmaps_v3.png': 'מפות כיסוי לכל שחקן',
                'line_distances_by_rally.png': 'מרחק מהקווים לפי ראלי', 'line_distances_0_749.png': 'מרחק מהקווים, 30 השניות הראשונות',
                'reaction_times_0_749.png': 'זמני תגובה, 30 השניות הראשונות', 'pace_reaction_0_749.png': 'שינויי קצב ותגובה, 30 השניות הראשונות'}[os.path.basename(p)],
     'התוצרים הגרפיים של הניתוח: איפה כל שחקן היה בכל שלב, כמה שטח כיסה, וכמה מהר הגיב.'),
    ('identity', 'זיהוי שחקנים ולוח התוצאות', ['coach_analysis/graz2022_final_player_id_sheet.jpg',
                                              'coach_analysis/review/scoreboard_points_47_54.jpg', 'site/court_story/scoreboard_49_52.png'],
     lambda p: {'graz2022_final_player_id_sheet.jpg': 'דף זיהוי השחקנים (רון עם סרט הקפטן הלבן)',
                'scoreboard_points_47_54.jpg': 'לוח התוצאות בנקודות 47–54',
                'scoreboard_49_52.png': 'הטעות בלוח בנקודה 49'}[os.path.basename(p)],
     'הבסיס לכל השאר: מי זה מי בכל קובץ, ואיך נמצאה הטעות של לוח התוצאות בנקודה 49.'),
    ('doubts', 'בדיקת ספקות', 'site/doubt_marks/stills/*.jpg', gap_cap,
     'פריימים שבהם חסרה נגיעה או שלא היה ברור מי נגע. בעל הפרויקט הכריע בכל אחד מהם בכלי הספקות, וההחלטות נכנסו ל־owner_decisions.csv.'),
    ('review', 'הכרעות בנקודות שבמחלוקת', 'review_clips/*.jpg',
     lambda p: f'נקודה {num(p.replace("_key_frames", ""))} · פריימי מפתח',
     'רצף פריימים שעליו הוכרע מי נגע אחרון בשתי הנקודות השנויות במחלוקת.'),
    ('site-chest', 'נגיעות חזה (אתר התוצאות הקודם)', 'site/built/touches/*.jpg', chest_cap,
     '99 נגיעות החזה כפי שהוצגו באתר התוצאות הראשון, לפני שתיקון השמות ובדיקות הבעלים נכנסו.'),
    ('site-frames', 'פריימים מאתר התוצאות הקודם', 'site/built/frames/*.jpg', lambda p: f'פריים {num(p)}',
     'פריימים לדוגמה עם גובה הכדור ומהירויות השחקנים, מהגרסה הראשונה של האתר.'),
    ('two-camera', 'ניסוי שתי מצלמות', 'data/experiments/two_camera/*', lambda p: os.path.basename(p),
     'ניסיון לשחזר את גובה הכדור משתי זוויות בעזרת הריפליי של השידור. הניסוי נגנז, והגובה מחושב היום מהצל של הכדור.'),
]

BUNDLED = {'evidence-touches', 'evidence-points'}  # many files: packed into a few script bundles (artifact file-count limit)
BUNDLE_MAX = 11_000_000
ASSETS = 'coach_analysis/gallery_assets'
os.makedirs(ASSETS, exist_ok=True)
bundles, cur = [], {}


def flush():
    global cur
    if cur:
        bundles.append(cur)
        cur = {}


sections, files = [], []
for gid, title, pat, cap, desc in GROUPS:
    paths = sorted(glob.glob(pat), key=lambda p: (num(p) if re.search(r'\d+\.\w+$', p) else 0, p)) if isinstance(pat, str) else pat
    paths = [p for p in paths if re.search(r'\.(jpe?g|png|webp)$', p, re.I)]
    items = []
    for p in paths:
        w, h = Image.open(p).size
        it = dict(src=p, cap=cap(p), w=w, h=h)
        if gid in BUNDLED:
            b64 = 'data:image/jpeg;base64,' + base64.b64encode(open(p, 'rb').read()).decode()
            if sum(map(len, cur.values())) + len(b64) > BUNDLE_MAX:
                flush()
            cur[p] = b64
            it['b'] = len(bundles)
        items.append(it)
        files.append(p)
    if gid in BUNDLED:
        flush()
    sections.append(dict(id=gid, title=title, desc=desc, items=items))

bundle_paths = []
for k, b in enumerate(bundles):
    bp = f'{ASSETS}/images_{k}.js'
    open(bp, 'w').write(f'GB[{k}]=' + json.dumps(b, separators=(',', ':')) + ';')
    bundle_paths.append(bp)

# the full video is split in three parts (per-file size limit); chapters hold the part and the time inside it
PARTS = [(1, 20), (21, 40), (41, 60)]
dur = lambda f: float(subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', f],
                                     capture_output=True, text=True).stdout)
chap, parts = [], []
for pi, (a, z) in enumerate(PARTS):
    part = f'{ASSETS}/rallies_{a}_{z}.mp4'
    if not os.path.exists(part):
        lst = f'{ASSETS}/list.txt'
        open(lst, 'w').write(''.join(f"file '../evidence/clips/r{i}.mp4'\n" for i in range(a, z + 1)))
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'concat', '-safe', '0', '-i', lst, '-c', 'copy',
                        '-movflags', '+faststart', part], check=True)
        os.remove(lst)
    parts.append(part)
    acc = 0.0
    for i in range(a, z + 1):
        chap.append(dict(r=i, p=pi, t=round(acc, 2), end=END.get(pe.loc[i].end_type, '') if i in pe.index else '',
                         w=HE.get(pe.loc[i].winner, '') if i in pe.index else ''))
        acc += dur(f'coach_analysis/evidence/clips/r{i}.mp4')

data = dict(sections=sections, chapters=chap, parts=parts, bundles=bundle_paths)
tpl = open('scripts/site/gallery_template.html', encoding='utf-8').read()
page = tpl.replace('/*DATA*/', 'const G=' + json.dumps(data, ensure_ascii=False, separators=(',', ':')) + ';')
page = page.replace('{{count}}', str(len(files)))
open(OUT, 'w', encoding='utf-8').write(page)
publish = parts + bundle_paths + [f for s_ in sections if s_['id'] not in BUNDLED for f in (i['src'] for i in s_['items'])]
json.dump(publish, open('coach_analysis/gallery_files.json', 'w'))
print('images', len(files), 'published files', len(publish), 'bundles', len(bundles), 'written', OUT, len(page) // 1024, 'KB')
