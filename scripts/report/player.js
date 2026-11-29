(function(){
/* one player for the whole report. window.FILM (optional) = {ST: {rally: start second inside the embedded film}, PU: {part: page url}, PO: {rally: part}}
   rallies listed in ST play from the film embedded in #vdata; every other rally loads video/short/sN.mp4.
   Evidence buttons (.evb, data-n = rally, data-t = second inside that rally's film) move the player next to them and stop at the end of that rally. */
var C=window.FILM||{},ST=C.ST||{},PU=C.PU||{},PO=C.PO||{};
var v=document.getElementById('vid'),now=document.getElementById('vnow'),player=document.getElementById('player'),home=document.getElementById('phome');
var bs=[].slice.call(document.querySelectorAll('.pt[data-n]')),byN={};bs.forEach(function(b){byN[b.dataset.n]=b});
var A=null,cur=null,seq=0,cache={},evN=null,evB=null;
function info(n){var b=byN[n];return b?'נקודה '+n+' · מערכה '+b.dataset.set+' · זכתה '+b.dataset.w+' · התוצאה אחריה: '+b.dataset.s:'נקודה '+n}
function mark(n){cur=n;bs.forEach(function(x){x.classList.toggle('on',x.dataset.n===n)});now.textContent=info(n)}
function inA(n){return ST[n]!==undefined}
function at(t){var c=null;for(var n in ST)if(ST[n]<=t+0.05&&(c===null||ST[n]>ST[c]))c=n;return c}
function play(){var p=v.play();if(p&&p.catch)p.catch(function(){})}
function seek(t){if(v.readyState>0)v.currentTime=t;else v.addEventListener('loadedmetadata',function(){v.currentTime=t},{once:true})}
function load(n){if(!cache[n])cache[n]=fetch('video/short/s'+n+'.mp4').then(function(r){if(!r.ok)throw new Error('HTTP '+r.status);return r.blob()}).then(function(bl){return URL.createObjectURL(new Blob([bl],{type:'video/mp4'}))}).catch(function(e){delete cache[n];throw e});return cache[n]}
function fail(n){now.textContent=info(n)+' · לא הצלחתי לטעון את הנקודה כאן. ';var k=PO[n],u=PU[k];if(u){var a=document.createElement('a');a.href=u+'#p'+n;a.target='_blank';a.rel='noopener';a.textContent='פתח אותה בחלק '+k;a.style.color='inherit';now.appendChild(a)}}
function show(n,t,doPlay){var my=++seq;mark(n);
 if(inA(n)){if(!A){now.textContent='טוען את הסרטון…';return}if(v.src!==A)v.src=A;seek(ST[n]+t);if(doPlay)play();return}
 now.textContent=info(n)+' · טוען…';
 load(n).then(function(u){if(my!==seq)return;if(v.src!==u)v.src=u;seek(t);now.textContent=info(n);if(doPlay)play();
  var i=bs.indexOf(byN[n]);if(!evN&&i>=0&&i<bs.length-1&&!inA(bs[i+1].dataset.n))load(bs[i+1].dataset.n).catch(function(){})}).catch(function(){if(my===seq)fail(n)})}
function dock(el){if(el)el.parentNode.insertBefore(player,el.nextSibling);else home.parentNode.insertBefore(player,home.nextSibling)}
function endEv(){evN=null;if(evB)evB.classList.remove('on');evB=null}
bs.forEach(function(b){b.addEventListener('click',function(e){e.preventDefault();endEv();dock(null);show(b.dataset.n,0,true)})});
[].forEach.call(document.querySelectorAll('.evb'),function(b){b.addEventListener('click',function(){endEv();evN=b.dataset.n;evB=b;b.classList.add('on');dock(b.closest('.evg'));show(b.dataset.n,parseFloat(b.dataset.t)||0,true);
 player.scrollIntoView({block:'nearest'})})});
v.addEventListener('timeupdate',function(){if(!A||v.src!==A)return;var n=at(v.currentTime);if(evN&&n!==evN&&v.currentTime>ST[evN]){v.pause();endEv();return}if(n&&n!==cur)mark(n)});
v.addEventListener('ended',function(){if(evN){endEv();return}var i=bs.indexOf(byN[cur]),nx=null;
 if(A&&v.src===A){for(var k=0;k<bs.length;k++)if(!inA(bs[k].dataset.n)){nx=bs[k];break}}else if(i>=0&&i<bs.length-1)nx=bs[i+1];if(nx)show(nx.dataset.n,0,true)});
var pa=document.getElementById('pall');if(pa)pa.addEventListener('click',function(){if(bs.length){endEv();dock(null);show(bs[0].dataset.n,0,true);player.scrollIntoView({block:'center'})}});
[].forEach.call(document.querySelectorAll('details.ev, details.evg'),function(x){x.addEventListener('toggle',function(){if(!x.open&&x.contains(player)){v.pause();endEv();dock(null)}})});
var d=document.getElementById('vdata');
if(d){now.textContent='טוען את הסרטון…';setTimeout(function(){var s64=d.textContent.replace(/\s/g,'');try{var s=atob(s64),n=s.length,u=new Uint8Array(n);for(var i=0;i<n;i++)u[i]=s.charCodeAt(i);A=URL.createObjectURL(new Blob([u],{type:'video/mp4'}))}catch(e){A='data:video/mp4;base64,'+s64}
 v.src=A;if(bs.length)mark(bs[0].dataset.n)},50)}
else if(bs.length){mark(bs[0].dataset.n);load(bs[0].dataset.n).then(function(u){if(!v.src)v.src=u}).catch(function(){})}
})();
