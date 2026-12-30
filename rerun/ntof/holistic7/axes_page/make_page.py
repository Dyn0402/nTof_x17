#!/usr/bin/env python3
"""make_page.py -- axes.html from data.json (data.py): which way do the axes of n_TOF's beam file point, and what does it change for the capsule."""
from pathlib import Path
H=Path(__file__).resolve().parent
T=r'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Which way does the n_TOF beam file point?</title><style>
:root{--bg:#fff;--ink:#191919;--mut:#666;--line:#e7e7e7;--soft:#f5f6f7;--slow:#2a78d6;--fast:#eb6834;--cap:#8a8a8a;--key:#eef4fb}
@media(prefers-color-scheme:dark){:root{--bg:#191919;--ink:#efefef;--mut:#a5a5a5;--line:#333;--soft:#232323;--slow:#4a8fe0;--fast:#e0703f;--cap:#9a9a9a;--key:#1d2834}}
*{box-sizing:border-box}body{margin:0 auto;max-width:1060px;padding:26px 18px 90px;background:var(--bg);color:var(--ink);font:16px/1.6 system-ui,sans-serif}
h1{font-size:29px;line-height:1.2;margin:0 0 6px}h2{font-size:21px;margin:42px 0 8px}p,li{max-width:74ch}.sub{color:var(--mut)}
.key{background:var(--key);border-radius:8px;padding:12px 18px;margin:16px 0}
.row{display:grid;grid-template-columns:1fr 1fr;gap:26px;align-items:start}@media(max-width:800px){.row{grid-template-columns:1fr}}
svg{width:100%;height:auto;display:block}svg text{fill:var(--ink);font:13px system-ui,sans-serif}svg .m{fill:var(--mut)}figure{margin:0}figcaption{color:var(--mut);font-size:14px;line-height:1.45;margin-top:6px}
.ctl{position:sticky;top:0;background:var(--bg);border-bottom:1px solid var(--line);padding:10px 0;z-index:3}
.ctl button{font:14px system-ui;padding:7px 12px;border:1px solid var(--cap);border-radius:7px;background:var(--bg);color:var(--ink);cursor:pointer;margin:0 6px 6px 0}.ctl button.on{background:var(--ink);color:var(--bg);border-color:var(--ink)}
.ctl label{display:flex;gap:12px;align-items:center;font-size:14px}.ctl input{flex:1;min-width:120px}
.num{display:flex;flex-wrap:wrap;gap:28px;margin:12px 0}.num b{display:block;font-size:26px;line-height:1.2;font-variant-numeric:tabular-nums}.num span{font-size:14px;color:var(--mut)}
table{border-collapse:collapse;font-size:15px;margin:10px 0;width:100%}td,th{text-align:left;padding:7px 10px 7px 0;border-bottom:1px solid var(--line);vertical-align:top}.wide{overflow-x:auto}
.q{border-top:1px solid var(--line);padding:14px 0}.q p{margin:0 0 6px}.q label{margin-right:18px;font-size:15px;white-space:nowrap}textarea{width:100%;font:15px system-ui;padding:8px;border:1px solid var(--cap);border-radius:7px;background:var(--bg);color:var(--ink)}
#copy{font:15px system-ui;padding:9px 16px;border-radius:7px;border:0;background:var(--ink);color:var(--bg);cursor:pointer}
</style></head><body>
<h1>Which way does the n_TOF beam file point?</h1>
<p class="sub">30 December 2026. An explanation of the axes question, with controls to try it and six questions for you at the end.</p>
<div class="key"><p style="margin:0"><b>In short.</b> The beam file from n_TOF gives positions in its own x and z. Its z axis points along the EAR1 beam line. We used its axes as if they were ours, and our z axis points east. This is the same as saying that <b>EAR1 lies due east of EAR2</b>. In n_TOF's own geometry, EAR1 lies to the <b>north-west</b>. Public CERN maps now give the same direction. We are therefore almost sure that north-west is right, and your confirmation would close the question.</p></div>

<h2>1. The two sets of axes</h2>
<p>Both files agree that y points up, along our beam. They can only differ by a turn in the horizontal plane. The map shows our hall from above, with north at the top. Our x points north, towards chamber D. Our z points east, towards chamber A.</p>
<div class="ctl"><div id="pre"></div><label>EAR1 beam points to <input id="s" type="range" min="0" max="359" step="1" aria-label="compass direction of the EAR1 beam"> <span id="sv" style="min-width:11ch"></span></label></div>
<div class="row" style="margin-top:14px"><figure><div id="map"></div><figcaption>Our hall from above. The thick arrow is the z axis of the beam file, which is the EAR1 beam. The size of the walls and the place of the door come from the n_TOF geometry. The chambers are not to scale.</figcaption></figure>
<figure><div id="cap"></div><figcaption>The capsule from above at the height of its centre, in the same orientation. Lines hold 50 % and 90 % of the neutrons. The orange beam stays, because our tracks fix it. The blue beam moves when you turn the axes.</figcaption></figure></div>
<div class="num"><div><b id="n1"></b><span>slow neutrons captured in the capsule's aluminium,<br>compared with our earlier simulation</span></div><div><b id="n2"></b><span>tracks from these captures, data / simulation<br>(simple version of the calculation)</span></div><div><b id="n3"></b><span>centre of the slow beam<br>from the capsule axis</span></div></div>

<h2>2. Why the direction matters</h2>
<div class="row"><div><p>The beam contains fast and slow neutrons, and their centres are not at the same place. In the simulation of n_TOF they are 4 mm apart at the height of the capsule.</p>
<p><b>Fast neutrons</b> make ¹²B in the carbon fibre of the capsule. We see the electrons of the ¹²B, so our own tracks tell us where the fast beam hits the capsule.</p>
<p><b>Slow neutrons</b> are captured in the aluminium and in the ³He. We need their position to calculate the captures and the expected X17. Our tracks do not measure it well. We therefore start from the fast beam and add the 4 mm from the simulation.</p>
<p>The 4 mm have a direction. In the beam file, the slow beam lies towards +x of the fast beam. To add this on our map, we must know where the x axis of the file points.</p></div>
<figure><div id="prof"></div><figcaption>The two beams in the axes of the file, 19.65 m above the target. Lines hold 50 % and 90 % of the neutrons. Zero is the axis of the beam pipe.</figcaption></figure></div>

<h2>3. The result for every direction</h2>
<p>The curve shows the ratio of data to simulation for the capture tracks, if the EAR1 beam pointed in each direction. A ratio of 1 means agreement. Agreement alone cannot decide the direction, because the ratio has other errors of about 20 %.</p>
<figure><div id="curve"></div><figcaption>Simple calculation: the fast beam stays at one place and only the direction of the 4 mm changes. Move over the curve to read values. The dashed line is the direction chosen above.</figcaption></figure>
<div class="wide"><table><tr><th>direction of the EAR1 beam</th><th>data / simulation, full fit</th><th>how well our ¹²B tracks and rates fit (χ², lower is better)</th></tr>
<tr><td>north-west, 322° (n_TOF geometry)</td><td>1.1 ± 0.2</td><td>24.1</td></tr><tr><td>east, 90° (what we used)</td><td>2.3 ± 0.7</td><td>22.7</td></tr><tr><td>south-east, 142° (opposite, as a control)</td><td>about 2.3</td><td>23.3</td></tr></table></div>
<p>In the full fit, the position and the lean of the capsule can also move. All three directions fit acceptably, with about 35 degrees of freedom. Our own data cannot decide between them. An earlier version of this page said that they prefer the old direction. That came mostly from a wrong sign for chamber C, which is now corrected.</p>

<h3 id="other">The same scan for our other measurements</h3>
<p>We repeated the fit of the capsule and the beam for 24 directions. For each direction we looked at four measurements. The first two compare an amount with the simulation, so they should be at 1. The last two say how well the shape of the data fits, so lower is better. Every scan uses the same dashed line for the direction from the map.</p>
<figure>__SCAN__<figcaption>Bands show the error of each ratio. In the two lower panels, a difference of 1 is one standard deviation, and a difference of 4 is two. The upper left panel is the full fit of the curve above.</figcaption></figure>
<figure>__SUM__<figcaption>Sum of all four measurements, and the sum without the number of captures. A difference of 1 is one standard deviation from the best direction, 4 is two and 9 is three.</figcaption></figure>
<p>__TEXT__</p>
<h3>Is our hall parallel to north?</h3>
<figure style="max-width:560px"><img src="hall_aerial.jpg" alt="Aerial photo of building 380 with a line along the east wall at 1 degree and a line at 10 degrees" style="width:100%;display:block"><figcaption>Building 380 from above, north is up. The red line follows the east wall. The yellow line shows what 10° would be. The building to the right leans by 4° the other way. Photo: swisstopo.</figcaption></figure>
<p>The wall is 1.1° clockwise from north, in the photo and in OpenStreetMap. An error of 10° would move the slow beam by only 0.7 mm, so it would not change the conclusion.</p>
<h2>4. The second correction: the height</h2>
<p>The beam becomes wider with the distance from the target. The fit of the capsule position used the beam at 19.3 m, but the capsule is at 19.65 m. There, the beam is 13 % wider. A wider beam moves the fitted beam centre away from the capsule, so fewer slow neutrons hit it. This works against the correction of the direction. Without any correction, the ratio of data to simulation was 1.5. With only the direction corrected it is 1.15, with only the height 2.4, and with both 1.3. These four numbers come from a simple calculation. New Geant4 runs with both corrections give 1.1 ± 0.2 (<a href="../report.html" style="color:inherit">report of round 7</a>).</p>

<h2>5. What speaks for each direction</h2>
<div class="wide"><table><tr><th></th><th>fact</th><th>weight</th></tr>
<tr><td>north-west</td><td>The geometry file of n_TOF turns our hall by 141.84° against the EAR1 beam. With this turn, the door is in the south wall and the beam stands in the west part of the hall, as in reality.</td><td>strong. The comment in the file says that the angle was matched by eye</td></tr>
<tr><td>north-west</td><td>Two public talks of 2013 show the EAR1 beam on a CERN map. Its direction there is 321 ± 2°. Together with aerial photos of our hall, this gives a turn of 140 ± 3°.</td><td>strong, and independent of the geometry file</td></tr>
<tr><td>another direction</td><td>An older n_TOF picture (2018) shows the EAR1 beam parallel to our hall.</td><td>excluded by the maps</td></tr>
<tr><td>east</td><td>Our tracks fit slightly better in one test and slightly worse in another.</td><td>none</td></tr></table></div>
<p>We also checked that the beam file really uses the axes of the geometry file. The places where the fast neutrons are made in the target follow the direction of the protons, as they should.</p>

<h2>6. Your input</h2>
<p>Please answer what you know. "Not sure" is useful too. Then copy the answers and paste them into our chat.</p>
<div id="qs"></div><p><label for="free">Anything else, or something that looks wrong on this page</label><textarea id="free" rows="3"></textarea></p><button id="copy">Copy my answers</button> <span id="ok" class="sub" role="status"></span><textarea id="out" rows="8" readonly style="display:none;margin-top:10px" aria-label="answers"></textarea>
<script>const D=__DATA__;D.cap=D.cap.map((_,i)=>[-3,-2,-1,0,1,2,3].reduce((q,j)=>q+D.cap[(i+j+72)%72]*[1,2,3,4,3,2,1][j+3],0)/16);
const N='http://www.w3.org/2000/svg',$=i=>document.getElementById(i),rad=Math.PI/180;
// positions are [north, east]; bearing b of the file's z axis: z = (cos b, sin b), x = z turned left seen along z = (sin b, -cos b)
const toMap=(x,z,b)=>{const c=Math.cos(b*rad),s=Math.sin(b*rad);return[x*s+z*c,-x*c+z*s]};
const dirs=['north','north-east','east','south-east','south','south-west','west','north-west'],name=b=>dirs[Math.round(b/45)%8];
const pre=[['n_TOF geometry: north-west',322],['What we used: east',90],['Opposite, as a control',142]];
const capAt=b=>{const a=((b+180)%360)/5,i=Math.floor(a),f=a-i;return D.cap[i%72]*(1-f)+D.cap[(i+1)%72]*f},ratio=b=>1.543/1.03/capAt(b);
const poly=(p,X,Y)=>'M'+p.map(q=>X(q).toFixed(1)+','+Y(q).toFixed(1)).join('L')+'Z';
const arrow=(x1,y1,x2,y2,c,w=2)=>{const a=Math.atan2(y2-y1,x2-x1),h=6+w*2,p=(d)=>`${x2-h*Math.cos(a+d)},${y2-h*Math.sin(a+d)}`;return`<line x1="${x1}" y1="${y1}" x2="${x2-h*.7*Math.cos(a)}" y2="${y2-h*.7*Math.sin(a)}" stroke="${c}" stroke-width="${w}"/><polygon points="${x2},${y2} ${p(.42)} ${p(-.42)}" fill="${c}"/>`};
function map(b){const k=.052,cx=205,cy=190,E=e=>cx+e*k,Y=n=>cy-n*k; // mm
 let s=`<svg viewBox="0 0 500 450" role="img" aria-label="Map of the hall with both sets of axes">`;
 s+=`<rect x="${E(-2520)}" y="${Y(2194)}" width="${6800*k}" height="${6000*k}" fill="var(--soft)" stroke="var(--cap)" stroke-width="3"/><line x1="${E(2900)}" x2="${E(4100)}" y1="${Y(-3806)}" y2="${Y(-3806)}" stroke="var(--bg)" stroke-width="6"/><text x="${E(3500)}" y="${Y(-3806)+18}" text-anchor="middle" class="m">door (south wall)</text>`;
 for(const[t,n,e,w,h]of[['D',560,0,46,14],['B',-560,0,46,14],['A',0,560,14,46],['C',0,-560,14,46]]){s+=`<rect x="${E(e)-w/2}" y="${Y(n)-h/2}" width="${w}" height="${h}" fill="var(--cap)"/>`}
 s+=`<text x="${cx+30}" y="${Y(560)+5}">D</text><text x="${cx+30}" y="${Y(-560)+5}">B</text><text x="${E(560)+12}" y="${cy-10}">A</text><text x="${E(-560)-22}" y="${cy+5}">C</text>`;
 s+=arrow(cx,cy,cx,Y(1500),'var(--mut)')+arrow(cx,cy,E(1700),cy,'var(--mut)')+`<text x="${cx+8}" y="${Y(1500)+6}" class="m">our x</text><text x="${E(1700)+5}" y="${cy+5}" class="m">our z</text>`;
 const L=150,z=toMap(0,1,b),x=toMap(1,0,b);s+=arrow(cx,cy,cx+x[1]*95,cy-x[0]*95,'var(--slow)',2)+arrow(cx,cy,cx+z[1]*L,cy-z[0]*L,'var(--slow)',5);
 const lab=(v,l,t,w)=>{let X=cx+v[1]*l,Y_=cy-v[0]*l-(Math.abs(v[0])<.3?16:0);return`<text x="${Math.min(Math.max(X,60),440)}" y="${Y_+4}" text-anchor="middle" font-weight="${w}" style="paint-order:stroke;stroke:var(--bg);stroke-width:4px">${t}</text>`};
 s+=lab(z,L+20,'file z = EAR1 beam',600)+lab(x,112,'file x',400);
 s+=`<circle cx="${cx}" cy="${cy}" r="4" fill="var(--ink)"/>`+arrow(465,75,465,30,'var(--ink)')+`<text x="465" y="92" text-anchor="middle">N</text><line x1="380" x2="${380+1000*k}" y1="435" y2="435" stroke="var(--ink)"/><text x="${386+1000*k}" y="440" class="m">1 m</text></svg>`;$('map').innerHTML=s}
function capv(b){const k=8.2,cx=175,cy=312,X=q=>cx+q[1]*k,Y=q=>cy-q[0]*k,F=D.fast;   // origin = capsule axis
 const sh=toMap(D.shift[0],D.shift[1],b),S=[F[0]+sh[0],F[1]+sh[1]];
 const C=(set,c,at)=>set.map(p=>p.map(q=>{const m=toMap(q[0]-c[0],q[1]-c[1],b);return[m[0]+at[0],m[1]+at[1]]}));
 let s=`<svg viewBox="0 0 500 450" role="img" aria-label="Capsule and the two beams from above"><defs><clipPath id="cl"><rect width="500" height="450"/></clipPath></defs><g clip-path="url(#cl)">`;
 s+=`<circle cx="${cx}" cy="${cy}" r="${12.5*k}" fill="var(--soft)" stroke="var(--cap)" stroke-width="2"/><circle cx="${cx}" cy="${cy}" r="${11.3*k}" fill="none" stroke="var(--cap)" stroke-width="5" opacity=".55"/><text x="${cx}" y="${cy+40}" text-anchor="middle" class="m">capsule, Ø 25 mm</text><path d="M${cx-5},${cy}h10M${cx},${cy-5}v10" stroke="var(--cap)"/>`;
 C(D.cont_fast,D.cf,F).forEach((p,i)=>s+=`<path d="${poly(p,X,Y)}" fill="none" stroke="var(--fast)" stroke-width="${i?1:2}" stroke-dasharray="${i?'4 4':''}"/>`);
 C(D.cont_slow,D.cs,S).forEach((p,i)=>s+=`<path d="${poly(p,X,Y)}" fill="${i?'none':'var(--slow)'}" fill-opacity=".10" stroke="var(--slow)" stroke-width="${i?1:2}" stroke-dasharray="${i?'4 4':''}"/>`);
 s+=arrow(X(F),Y(F),X(S),Y(S),'var(--ink)',2)+`<circle cx="${X(F)}" cy="${Y(F)}" r="6" fill="var(--fast)" stroke="var(--bg)" stroke-width="2"/><circle cx="${X(S)}" cy="${Y(S)}" r="6" fill="var(--slow)" stroke="var(--bg)" stroke-width="2"/></g>`;
 s+=`<g><circle cx="18" cy="20" r="6" fill="var(--fast)"/><text x="30" y="25">fast beam (from our ¹²B tracks)</text><circle cx="18" cy="42" r="6" fill="var(--slow)"/><text x="30" y="47">slow beam (fast + 4 mm)</text></g><text x="490" y="25" text-anchor="end" class="m">north ↑  east →</text><line x1="390" x2="${390+10*k}" y1="435" y2="435" stroke="var(--ink)"/><text x="${390+5*k}" y="428" text-anchor="middle" class="m">10 mm</text></svg>`;$('cap').innerHTML=s;
 $('n1').textContent='× '+capAt(b).toFixed(2);$('n2').textContent=ratio(b).toFixed(1);$('n3').textContent=Math.hypot(S[0],S[1]).toFixed(0)+' mm'}
function prof(){const k=8,cx=230,cy=215,X=q=>cx+q[0]*k,Y=q=>cy-q[1]*k;let s='<svg viewBox="0 0 460 430" role="img" aria-label="Fast and slow beam in the axes of the file">';
 for(const t of[-20,-10,0,10,20])s+=`<line x1="${cx+t*k}" x2="${cx+t*k}" y1="35" y2="395" stroke="var(--line)"/><line x1="50" x2="410" y1="${cy-t*k}" y2="${cy-t*k}" stroke="var(--line)"/><text class="m" x="${cx+t*k}" y="410" text-anchor="middle">${t}</text><text class="m" x="44" y="${cy-t*k+4}" text-anchor="end">${t}</text>`;
 [[D.cont_fast,'--fast'],[D.cont_slow,'--slow']].forEach(([C,c])=>C.forEach((p,i)=>s+=`<path d="${poly(p,X,Y)}" fill="none" stroke="var(${c})" stroke-width="${i?1:2}" stroke-dasharray="${i?'4 4':''}"/>`));
 s+=`<circle cx="${X(D.cf)}" cy="${Y(D.cf)}" r="6" fill="var(--fast)" stroke="var(--bg)" stroke-width="2"/><circle cx="${X(D.cs)}" cy="${Y(D.cs)}" r="6" fill="var(--slow)" stroke="var(--bg)" stroke-width="2"/><circle cx="60" cy="14" r="6" fill="var(--fast)"/><text x="72" y="19">fast, 14–100 MeV</text><circle cx="230" cy="14" r="6" fill="var(--slow)"/><text x="242" y="19">slow, 3.5–11 ms</text><text x="410" y="427" text-anchor="end" class="m">file x (mm)</text><text x="16" y="215" transform="rotate(-90 16 215)" text-anchor="middle" class="m">file z (mm)</text></svg>`;$('prof').innerHTML=s}
let cur=322;const W=900,Hh=300,x0=52,x1=885,y0=250,y1=34,cX=b=>x0+(x1-x0)*b/360,cY=r=>y0-(y0-y1)*r/3;
function curve(h){let s=`<svg viewBox="0 0 ${W} ${Hh}" id="cv" role="img" aria-label="Data over simulation against direction">`;
 for(const r of[0,1,2,3])s+=`<line x1="${x0}" x2="${x1}" y1="${cY(r)}" y2="${cY(r)}" stroke="var(${r==1?'--cap':'--line'})"/><text class="m" x="${x0-8}" y="${cY(r)+4}" text-anchor="end">${r}</text>`;
 [['N',0],['NE',45],['E',90],['SE',135],['S',180],['SW',225],['W',270],['NW',315],['N',360]].forEach(([t,b])=>s+=`<text class="m" x="${cX(b)}" y="${y0+19}" text-anchor="middle">${t}</text>`);
 s+=`<text class="m" x="${(x0+x1)/2}" y="${y0+42}" text-anchor="middle">direction of the EAR1 beam</text><text class="m" x="${x0}" y="16">data / simulation</text><line x1="${cX(cur)}" x2="${cX(cur)}" y1="${y1}" y2="${y0}" stroke="var(--ink)" stroke-dasharray="3 4"/>`;
 let p='';for(let b=0;b<=360;b+=2)p+=(b?'L':'M')+cX(b).toFixed(1)+','+cY(ratio(b%360)).toFixed(1);s+=`<path d="${p}" fill="none" stroke="var(--slow)" stroke-width="2.5"/>`;
 [[90,'used until now','middle',0],[322,'n_TOF geometry','end',0],[142,'opposite','start',0]].forEach(([b,t,a])=>s+=`<circle cx="${cX(b)}" cy="${cY(ratio(b))}" r="6" fill="var(--ink)" stroke="var(--bg)" stroke-width="2"/><text x="${cX(b)+(a=='start'?6:a=='end'?-8:0)}" y="${cY(ratio(b))+(b==322?-14:24)}" text-anchor="${a}">${t}</text>`);
 if(h!=null)s+=`<circle cx="${cX(h)}" cy="${cY(ratio(h))}" r="5" fill="var(--slow)"/><text x="${Math.min(Math.max(cX(h),110),W-110)}" y="${cY(ratio(h))-24}" text-anchor="middle" font-weight="600" style="paint-order:stroke;stroke:var(--bg);stroke-width:4px">${Math.round(h)}° ${name(h)}: ${ratio(h).toFixed(1)}</text>`;
 $('curve').innerHTML=s+`<rect x="${x0}" y="${y1}" width="${x1-x0}" height="${y0-y1}" fill="transparent"/></svg>`}
$('curve').onpointermove=e=>{const r=$('cv').getBoundingClientRect(),b=((e.clientX-r.left)/r.width*W-x0)/(x1-x0)*360;curve(b>=0&&b<360?b:null)};$('curve').onpointerleave=()=>curve();
function set(b){cur=+b;$('s').value=cur;$('sv').textContent=cur+'° '+name(cur);[...$('pre').children].forEach((q,i)=>{q.classList.toggle('on',pre[i][1]==cur);q.setAttribute('aria-pressed',pre[i][1]==cur)});map(cur);capv(cur);curve()}
pre.forEach(([t,b])=>{const q=document.createElement('button');q.textContent=t;q.onclick=()=>set(b);$('pre').append(q)});$('s').oninput=e=>set(e.target.value);prof();set(322);
const Q=[['EAR1 lies to the north-west','Seen from the target, the EAR1 beam line runs to the north-west, about parallel to the direction in which the protons arrive.'],
['Chamber D north, chamber A east','In the hall, chamber D was on the north side and chamber A on the east side. The door is in the south wall.'],
['Chambers parallel to the walls','The chambers were parallel to the walls of the hall within a few degrees.'],
['Capsule towards B and C','The capsule was about 13 mm off the centre of the fast beam, towards the corner between chambers B (south) and C (west). It also leaned by several degrees.'],
['Capsule at 19.65 m','The middle of the capsule was about 19.65 m above the centre of the target. We take this height from neutron resonances.'],
['Beam file axes','The x and z of the n_TOF beam files are the axes of their FLUKA geometry, with z along the EAR1 beam.']];
Q.forEach(([t,x],i)=>{$('qs').insertAdjacentHTML('beforeend',`<fieldset class="q" style="border-width:1px 0 0;margin:0"><p><b>${i+1}. ${t}.</b> ${x}</p>${['Yes','No','Not sure'].map(v=>`<label><input type="radio" name="q${i}" value="${v}"> ${v}</label>`).join('')}<textarea id="c${i}" rows="1" placeholder="Comment (optional)" aria-label="Comment on ${t}" style="margin-top:8px"></textarea></fieldset>`)});
$('copy').onclick=async()=>{const t='Axes page, my answers:\n'+Q.map(([q],i)=>`${i+1}. ${q}: ${(document.querySelector(`input[name=q${i}]:checked`)||{value:'(no answer)'}).value}${$('c'+i).value?' - '+$('c'+i).value:''}`).join('\n')+($('free').value?'\nOther: '+$('free').value:'');$('out').style.display='block';$('out').value=t;try{await navigator.clipboard.writeText(t);$('ok').textContent='Copied.'}catch(e){$('out').select();$('ok').textContent='Copy the text below.'}};
</script></body></html>'''

# Static figures for viewers that block scripts (the Claude Hub's file viewer): Chrome draws the page once per direction, the SVGs are put into the HTML; with scripts on, the page draws over them.
import re,subprocess,tempfile
import csv,math
Rw=[{k:float(v) for k,v in r.items()} for r in csv.DictReader(open(H/'scan.csv'))]
def panel(w,h,title,series,ymax,yt,one=False,xl=False,off=(0,0)):   # series: (values, errors or None, css colour, dash)
    x=lambda b:38+(w-50)*b/360; y=lambda v:h-34-(h-66)*min(max(v,0),ymax)/ymax; e=[r['ear1'] for r in Rw]; cyc=lambda v:[(e[-1]-360,v[-1])]+list(zip(e,v))+[(e[0]+360,v[0])]
    def ends(v):
        c=cyc(v); a=c[0][1]+(c[1][1]-c[0][1])*(0-c[0][0])/(c[1][0]-c[0][0]); return [(0,a)]+c[1:-1]+[(360,a)]
    s=f'<g transform="translate({off[0]},{off[1]})"><text x="38" y="16" font-weight="600">{title}</text>'
    for v in yt: s+=f'<line x1="38" x2="{w-12}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="var({"--cap" if one and v==1 else "--line"})"/><text class="m" x="32" y="{y(v)+4:.1f}" text-anchor="end">{v:g}</text>'
    for n,b in (('N',0),('E',90),('S',180),('W',270),('N',360)): s+=f'<text class="m" x="{x(b):.1f}" y="{h-16}" text-anchor="middle">{n}</text>'
    s+=f'<line x1="{x(321.84):.1f}" x2="{x(321.84):.1f}" y1="26" y2="{h-34}" stroke="var(--ink)" stroke-dasharray="3 4"/>'
    for v,er,c,da in series:
        if er: up=ends([a*math.exp(q) for a,q in zip(v,er)]); lo=ends([a*math.exp(-q) for a,q in zip(v,er)]); s+='<path d="M'+'L'.join(f'{x(b):.1f},{y(q):.1f}' for b,q in up+lo[::-1])+f'Z" fill="var({c})" opacity=".18"/>'
        s+='<path d="M'+'L'.join(f'{x(b):.1f},{y(q):.1f}' for b,q in ends(v))+f'" fill="none" stroke="var({c})" stroke-width="2.5"{da}/>'
    return s+'</g>'
col=lambda k:[r[k] for r in Rw]; rel=lambda v:[a-min(v) for a in v]; hy=lambda a,k:[math.hypot(a,r[k]) for r in Rw]
SCAN='<svg viewBox="0 0 900 480" role="img" aria-label="Four measurements against the direction of the EAR1 beam">'+panel(450,235,'Captures in the capsule, data / simulation',[(col('ratio|t+r'),hy(.16,'lnerr|t+r'),'--slow','')],3,(0,1,2,3),True)+panel(450,235,'Amount of ¹²B, data / calculation',[(col('y12|t+r'),[.28]*24,'--slow','')],3,(0,1,2,3),True,off=(450,0))+panel(450,235,'Shape of the ¹²B tracks and rates, χ² above the best',[(col('c_shape'),None,'--slow','')],12,(0,4,8,12),off=(0,240))+panel(450,235,'Place of the captures against ¹²B, χ² above the best',[(col('c_pos'),None,'--slow','')],12,(0,4,8,12),off=(450,240))+'</svg>'
no=[r['c_shape']+r['c_pos']+r['c_b12'] for r in Rw]; at=lambda v,b:min(zip(col('ear1'),v),key=lambda q:abs(q[0]-b))[1]
SUM='<svg viewBox="0 0 900 290" role="img" aria-label="Sum of the four measurements"><g transform="translate(0,34)">'+panel(900,250,'',[(rel(col('sum')),None,'--slow',''),(rel(no),None,'--fast',' stroke-dasharray="7 4"')],16,(0,1,4,9,16))+'</g><circle cx="44" cy="14" r="6" fill="var(--slow)"/><text x="56" y="19">all four measurements</text><circle cx="250" cy="14" r="6" fill="var(--fast)"/><text x="262" y="19">without the number of captures (dashed)</text><text x="885" y="19" text-anchor="end" class="m">χ² above the best direction</text></svg>'
A4=rel(col('sum')); N3=rel(no); best=col('ear1')[A4.index(0)]; print('best',best,'map',at(A4,322),'old',at(A4,90),'| without captures: map',at(N3,322),'old',at(N3,90),'max',max(N3))
TEXT=f'<b>All four together prefer the direction from the map.</b> The best direction of the sum is {best:.0f}°, and the direction from the map, 322°, is only {at(A4,322):.1f} above it. The old direction, 90°, is about {at(A4,90):.0f} above it, which is more than three standard deviations. However, most of this comes from one measurement, the number of captures. The other three change little with the direction, and without the number of captures they cannot decide. The number of captures also needs a correct simulation of everything else. We therefore read this as a good consistency check, and the map stays the main evidence.'
T=T.replace('__SCAN__',SCAN).replace('__SUM__',SUM).replace('__TEXT__',TEXT)
T=T.replace('__DATA__',(H/'data.json').read_text())
def drawn(b):
    with tempfile.TemporaryDirectory() as d:
        f=Path(d)/'p.html'; f.write_text(T.replace('prof();set(322);',f'prof();set({b});'))
        s=subprocess.run(['google-chrome','--headless','--disable-gpu','--dump-dom',f.as_uri()],capture_output=True,text=True,timeout=60).stdout
    g=lambda i:re.search(rf'<div id="{i}">(<svg.*?</svg>)</div>',s,re.S)[1]
    return {k:g(k) for k in('map','cap','prof','curve')}|{k:re.search(rf'<b id="{k}">(.*?)</b>',s)[1] for k in('n1','n2','n3')}
A,B=drawn(322),drawn(90)
for k in('map','cap','prof','curve'): T=T.replace(f'<div id="{k}"></div>',f'<div id="{k}">{A[k]}</div>')
for k in('n1','n2','n3'): T=T.replace(f'<b id="{k}"></b>',f'<b id="{k}">{A[k]}</b>')
old=B['cap'].replace('id="cl"','id="cl2"').replace('url(#cl)','url(#cl2)')
NS=f"""<noscript><style>.ctl,#copy,.free{{display:none}}</style><h3>The same with the axes that we used until now (EAR1 to the east)</h3><div class="row"><figure>{B['map']}</figure><figure>{old}</figure></div>
<p>With the old axes, the blue beam moves away from the capsule. The captures are then {B['n1']} of the earlier simulation, the ratio of data to simulation is {B['n2']}, and the slow beam is {B['n3']} from the capsule axis.</p>
<p class="sub">This viewer does not run scripts, so the slider is not shown. Open the file in a normal browser to use it.</p></noscript>"""
T=T.replace('<h2>2. Why the direction matters</h2>',NS+'\n<h2>2. Why the direction matters</h2>',1)
q=re.findall(r"\['([^']+)','([^']+)'\]",T[T.index('const Q='):T.index('Q.forEach')]); assert len(q)==6
T=T.replace('<div id="qs"></div>','<div id="qs"></div><noscript><ol>'+''.join(f'<li><b>{a}.</b> {b}</li>' for a,b in q)+'</ol><p>Please answer in the chat, for example "1 yes, 2 yes, 3 not sure".</p></noscript>').replace('<p><label for="free">','<p class="free"><label for="free">')
(H/'axes.html').write_text(T); print('axes.html',(H/'axes.html').stat().st_size)
