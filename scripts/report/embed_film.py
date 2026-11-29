"""Put the short Design v12 match film inside the report page itself, so it plays even where the viewer
does not load files published beside the page (no cookies to the artifact's own address, e.g. some phone apps).
The film is shrunk to fit the 16 MB page limit (640x360, 12.5 fps, ~85 kb/s), stored as base64, turned into a
blob: URL on load (data: URL as a fallback), and the point buttons seek inside it.
usage: python scripts/report/embed_film.py IN.html OUT.html [FILM.mp4]
"""
import base64, json, os, re, subprocess, sys

M = 'scripts/video/design_v12/cache/match'
src, out = sys.argv[1], sys.argv[2]
film = sys.argv[3] if len(sys.argv) > 3 else None
if film is None:
    film = os.path.join(os.path.dirname(out), 'match_v12_embed.mp4')
    full = 'coach_analysis/video/match_v12_short.mp4'
    for p in (1, 2):
        subprocess.check_call(['ffmpeg', '-v', 'error', '-y', '-i', full, '-vf', 'scale=640:360,fps=12.5', '-c:v', 'libx264', '-preset', 'veryslow', '-b:v', '85k', '-pass', str(p), '-an']
                              + (['-f', 'null', '/dev/null'] if p == 1 else ['-pix_fmt', 'yuv420p', '-movflags', '+faststart', film]))

dur = lambda f: float(subprocess.check_output(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', f]))
start, t = {}, 0.0
for i in range(1, 61):
    f = f'{M}/p{i}.short.mp4'
    if os.path.exists(f): start[str(i)] = round(t, 2); t += dur(f)

h = open(src).read()
a = h.index("<script>(function(){var v=document.getElementById('vid')"); b = h.index('</script>', a) + len('</script>')
js = """<script>(function(){var v=document.getElementById('vid'),now=document.getElementById('vnow'),bs=[].slice.call(document.querySelectorAll('.pt:not([disabled])')),ST=%s,cur=null;
function at(t){var c=null;bs.forEach(function(b){if(ST[b.dataset.n]<=t+0.05)c=b});return c}
function show(b){if(b===cur)return;cur=b;bs.forEach(function(x){x.classList.toggle('on',x===b)});if(b)now.textContent='נקודה '+b.dataset.n+' · מערכה '+b.dataset.set+' · זכתה '+b.dataset.w+' · התוצאה אחריה: '+b.dataset.s}
function go(b,play){if(!v.src)return;v.currentTime=ST[b.dataset.n]+0.01;show(b);if(play){var p=v.play();if(p&&p.catch)p.catch(function(){})}}
bs.forEach(function(b){b.addEventListener('click',function(){go(b,true)})});v.addEventListener('timeupdate',function(){show(at(v.currentTime))});
var pa=document.getElementById('pall');if(pa)pa.addEventListener('click',function(){if(bs.length){go(bs[0],true);v.scrollIntoView({block:'center'})}});
now.textContent='טוען את הסרטון…';
setTimeout(function(){var d=document.getElementById('vdata').textContent.replace(/\\s/g,'');try{var s=atob(d),n=s.length,u=new Uint8Array(n);for(var i=0;i<n;i++)u[i]=s.charCodeAt(i);
v.src=URL.createObjectURL(new Blob([u],{type:'video/mp4'}))}catch(e){v.src='data:video/mp4;base64,'+d}
var tried=false;v.addEventListener('error',function(){if(!tried&&v.src.indexOf('blob:')===0){tried=true;v.src='data:video/mp4;base64,'+d}else now.textContent='הדפדפן לא הצליח לנגן את הסרטון'});
v.addEventListener('loadedmetadata',function(){show(bs[0])},{once:true})},50)})();</script>""" % json.dumps(start)
h = h[:a] + js + h[b:]
h = re.sub(r'<p class="lead">כל 59 הנקודות[^<]*</p>', '<p class="lead">כל 59 הנקודות בסרטון אחד של כ־17 דקות, ברזולוציה נמוכה כדי שיעלה בכל מכשיר. לוחצים על מספר כדי לקפוץ לנקודה.</p>', h)
h = h.replace('</footer>', '</footer>\n<script type="application/octet-stream" id="vdata">' + base64.b64encode(open(film, 'rb').read()).decode() + '</script>', 1)
open(out, 'w').write(h); print(out, round(len(h.encode()) / 1e6, 2), 'MB', len(start), 'points')
