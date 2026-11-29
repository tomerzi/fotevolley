"""The match report with part 1 of the film inside it, plus one page per further part (2-5).
Each page embeds its own part (960x540, base64 -> blob: URL, so it plays on an iPhone without loading other files).
Point buttons of the page's own part seek inside its film; the others link to the page of their part (#pN jumps there).
usage: python scripts/report/film_pages.py OUTDIR [urls.json]     urls.json = {"2": "https://claude.ai/artifact/...", ...}
"""
import base64, json, os, re, subprocess, sys

M = 'scripts/video/design_v12/cache/match'; PD = 'coach_analysis/video/parts'
PARTS = {1: (1, 16), 2: (17, 27), 3: (28, 36), 4: (37, 48), 5: (49, 60)}
out = sys.argv[1]; URL = json.load(open(sys.argv[2])) if len(sys.argv) > 2 and os.path.exists(sys.argv[2]) else {}
REPORT_URL = URL.get('report', '')
dur = lambda f: float(subprocess.check_output(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', f]))
part_of, start = {}, {}
for k, (a, b) in PARTS.items():
    t = 0.0
    for i in range(a, b + 1):
        f = f'{M}/p{i}.short.mp4'
        if os.path.exists(f): part_of[i] = k; start[i] = round(t, 2); t += dur(f)

R = open('coach_analysis/match_report_full.html').read()
head = R[:R.index('<div dir="rtl"')]
vs = R.index('<section id="video"'); ve = R.index('</section>', vs) + len('</section>')
video = R[vs:ve]
JS = """<script>(function(){var v=document.getElementById('vid'),now=document.getElementById('vnow'),bs=[].slice.call(document.querySelectorAll('button.pt:not([disabled])')),ST=%s,cur=null;
function at(t){var c=null;bs.forEach(function(b){if(ST[b.dataset.n]<=t+0.05)c=b});return c}
function show(b){if(b===cur)return;cur=b;bs.forEach(function(x){x.classList.toggle('on',x===b)});if(b)now.textContent='נקודה '+b.dataset.n+' · מערכה '+b.dataset.set+' · זכתה '+b.dataset.w+' · התוצאה אחריה: '+b.dataset.s}
function go(b,play){if(!v.src)return;v.currentTime=ST[b.dataset.n]+0.01;show(b);if(play){var p=v.play();if(p&&p.catch)p.catch(function(){})}}
bs.forEach(function(b){b.addEventListener('click',function(){go(b,true)})});v.addEventListener('timeupdate',function(){show(at(v.currentTime))});
var pa=document.getElementById('pall');if(pa)pa.addEventListener('click',function(){if(bs.length){go(bs[0],true);v.scrollIntoView({block:'center'})}});
now.textContent='טוען את הסרטון…';
setTimeout(function(){var d=document.getElementById('vdata').textContent.replace(/\\s/g,'');try{var s=atob(d),n=s.length,u=new Uint8Array(n);for(var i=0;i<n;i++)u[i]=s.charCodeAt(i);
v.src=URL.createObjectURL(new Blob([u],{type:'video/mp4'}))}catch(e){v.src='data:video/mp4;base64,'+d}
var tried=false;v.addEventListener('error',function(){if(!tried&&v.src.indexOf('blob:')===0){tried=true;v.src='data:video/mp4;base64,'+d}else now.textContent='הדפדפן לא הצליח לנגן את הסרטון'});
v.addEventListener('loadedmetadata',function(){var m=/^#p(\\d+)$/.exec(location.hash||''),b=m&&document.getElementById('pt'+m[1]);if(b&&b.tagName==='BUTTON'){go(b,false);v.scrollIntoView({block:'center'})}else show(bs[0])},{once:true})},50)})();</script>"""
CSS = """<style>a.pt { display: grid; place-items: center; text-decoration: none; opacity: .55 } a.pt:hover { opacity: 1 }
.parts { display: flex; flex-wrap: wrap; gap: 8px; align-items: center } .parts span { font-size: 14px; color: var(--hero-muted) }
.parts a, .parts b { font: 700 14px var(--font); padding: 6px 14px; border-radius: 999px; text-decoration: none; color: var(--hero-fg); border: 1px solid rgba(255, 255, 255, .3) }
.parts b { background: var(--hero-fg); color: var(--hero) } .parts a:hover { border-color: var(--hero-fg) }
.back { color: var(--hero-fg) }</style>"""


def page_video(k):
    a, b = PARTS[k]
    def btn(m):
        n = int(m.group(1)); tag = m.group(0)
        if n not in part_of or part_of[n] == k: return tag
        u = URL.get(str(part_of[n]))
        if not u: return tag.replace('<button type="button"', '<button type="button" disabled title="בחלק אחר"', 1)
        tag = re.sub(r'<button type="button" class="([^"]*)"', rf'<a class="\1" href="{u}#p{n}" target="_blank" rel="noopener" title="נקודה {n}, בחלק {part_of[n]}"', tag)
        return tag[:-len('</button>')] + '</a>'
    v = re.sub(r'<button type="button" class="pt[^>]*data-n="(\d+)"[^>]*>\d+</button>', btn, video)
    nav = '<div class="parts"><span>חלקי הסרטון:</span>' + ''.join(
        f'<b>חלק {j} · נק׳ {PARTS[j][0]}–{PARTS[j][1]}</b>' if j == k else
        (f'<a href="{URL[str(j)] if j != 1 else REPORT_URL}" target="_blank" rel="noopener">חלק {j} · נק׳ {PARTS[j][0]}–{PARTS[j][1]}</a>' if (URL.get(str(j)) if j != 1 else REPORT_URL) else f'<span>חלק {j} · נק׳ {PARTS[j][0]}–{PARTS[j][1]}</span>')
        for j in PARTS) + '</div>'
    v = re.sub(r'<h2>[^<]*</h2>', f'<h2>המשחק בסרטון · חלק {k} מתוך 5</h2>', v, 1)
    v = re.sub(r'<p class="lead">.*?</p>\s*<p><button[^>]*id="pall"[^>]*>[^<]*</button></p>',
               f'<p class="lead">נקודות {a} עד {b}. כל הסרטון מחולק לחמישה חלקים כדי שיעלה באיכות טובה בכל מכשיר, גם באייפון. לוחצים על מספר כדי לקפוץ לנקודה; מספר חיוור פותח את החלק שבו הוא נמצא.</p>\n{nav}\n<p><button type="button" class="pall" id="pall">▶ נגן את חלק {k} מההתחלה</button></p>', v, 1, re.S)
    st = {str(i): start[i] for i in start if part_of[i] == k}
    data = base64.b64encode(open(f'{PD}/part{k}.mp4', 'rb').read()).decode()
    return v, JS % json.dumps(st), data


os.makedirs(out, exist_ok=True)
for k in PARTS:
    v, js, data = page_video(k)
    if k == 1:
        v = video.replace('<h2>', '<h2>', 1)
        v = re.sub(r'<p class="lead">.*?</p>', '<p class="lead">כל 59 הנקודות כאן, באיכות גבוהה. הן מתנגנות ברצף, וכשנקודה נגמרת הבאה מתחילה לבד. אפשר גם ללחוץ על מספר כדי לקפוץ לנקודה.</p>', v, count=1, flags=re.S)
        cfg = dict(ST={str(i): start[i] for i in start if part_of[i] == 1}, PU=URL, PO={str(i): part_of[i] for i in part_of})
        h = R[:vs] + v + R[ve:]
        a = h.index("<script>(function(){\n/* one player")
        h = h[:a] + '<script>window.FILM=' + json.dumps(cfg) + ';</script>' + h[a:]
        h = h.replace('</style>', '</style>\n' + CSS, 1)
        h = h.replace('</footer>', '</footer>\n<script type="application/octet-stream" id="vdata">' + data + '</script>', 1)
        name = 'match_report_full.html'
    else:
        a, b = PARTS[k]
        back = f'<a class="back" href="{REPORT_URL}" target="_blank" rel="noopener">לדוח המלא ←</a>' if REPORT_URL else ''
        h = (head.replace('<title>דוח משחק ישראל–ברזיל</title>', f'<title>סרטון המשחק · חלק {k}</title>') + CSS +
             '<div dir="rtl" lang="he">\n<header class="hero"><div class="in"><p class="eyebrow">פוצ׳יוולי · גמר EFVL World Challenge · גראץ 2022</p>'
             f'<h1>ישראל נגד ברזיל · חלק {k}</h1><p class="sub">נקודות {a} עד {b}, בעיצוב v12. {back}</p></div></header>\n<main class="wrap">\n'
             + v + '\n</main></div>\n' + js + '\n<script type="application/octet-stream" id="vdata">' + data + '</script>')
        name = f'match_film_part{k}.html'
    open(os.path.join(out, name), 'w').write(h); print(name, round(len(h.encode()) / 1e6, 2), 'MB')
