import json
def rep(p,L):
    t=open(p,encoding='utf-8').read()
    for a,b in L: assert t.count(a)==1,(t.count(a),a[:60]); t=t.replace(a,b)
    open(p,'w',encoding='utf-8').write(t)
rep('export_capsule.py',[
("profile: overview_2026-12-27/data/height.json;","profile: overview_2026-12-27/data/height.json; heights by source: $WORK_DATA/ntof_pass2/holistic9/heights/h2.csv (numbers copied below);"),
("import json, math, os, re\n","import json, math, os, re\nimport numpy as np\n"),
("table=True), dict(type='points', name='measured, 40 to 75 ms'","table=True), dict(type='line', name='simulated, 35 mm lower', color='ink', x=y, y=r4(np.interp(np.array(y) + 35, y, g[a, 'closure: whole wrap'], right=0)), table=True), dict(type='points', name='measured, 40 to 75 ms'"),
("json.dump(O, open(H + '/data/capsule.json'","""# height of the capsule from two kinds of tracks, each compared with its own Geant4 sample; errors from resampling data and simulation (holistic9/heights/h2.py)
S = [('A', '¹²B electrons', -35.4, .5, 'b12'), ('C', '¹²B electrons', -33.5, 1.0, 'b12'), ('D', '¹²B electrons', -36.0, .6, 'b12'), ('A', 'captures, 4–12 ms', -36.7, 1.5, 'cap'), ('C', 'captures, 4–12 ms', -34.8, .7, 'cap')]
O['sources'] = dict(type='rows', aria='Height of the capsule from two kinds of tracks', lab=215, x=dict(min=-42, max=-28, ticks=[-40, -36, -32, -28], label='height of the capsule against the drawn place [mm]'), rows=[dict(name=f'{k}, {a}', v=v, lo=round(v - e, 1), hi=round(v + e, 1), color=c, label=f'−{-v:.1f} ± {e:.1f} mm') for a, k, v, e, c in S])
json.dump(O, open(H + '/data/capsule.json'"""),
("'30 to 40 mm lower,'","'35 ± 3 mm lower,'")])
rep('sections/03_capsule.html',[
("<h1>The ³He capsule: 30 to 40 mm lower than drawn","<h1>The ³He capsule: 35 mm lower than drawn"),
("the capsule hung 30 to 40 mm below the drawn place","the capsule hung 35 ± 3 mm below the drawn place"),
("with its mean at about +7 mm.","with its mean at about +7 mm. The solid line is the same image moved down by 35 mm."),
("The ¹²B electrons prefer a shift of −30 to −32 mm in all three chambers. Tracks from early captures, which come mainly from the aluminium nose, prefer −38 to −40 mm in chambers A and C. We do not know why the two differ, so we quote 30 to 40 mm. The possibility that the chambers themselves were displaced by this amount is excluded, because the plastic scintillator bars behind them see the edges of the chambers at the expected height.</p>",
"""We did this for two kinds of tracks. The ¹²B electrons come from the whole carbon wrap. The electrons from early neutron captures come mainly from the aluminium nose, so on average they start about 28 mm lower. Each kind is compared with its own simulation, so both must give the same height of the capsule.</p>
<figure><h4>Electrons from ¹²B and from captures give the same height</h4><p class="sub">Height of the capsule against the drawn place, for each chamber and each kind of track. The errors contain the statistics of the data and of the simulation.</p><div class="chart" data-chart="capsule/sources"></div><figcaption>The captures give a height that is 1.3 ± 1.0 mm lower than the one from ¹²B, which is no significant difference. Chamber D has no capture result, because it is not usable at early times.</figcaption></figure>
<p>We therefore quote one height, 35 ± 3 mm below the drawn place. The error is our judgement. It is larger than the errors in the figure, because the ¹²B tracks in the upper and in the lower half of a chamber give heights that differ by 5 mm (A) and 8 mm (C). In chamber C the captures show the same difference, so there it comes from the chamber and not from the capsule. The height is measured against the middle of the chambers. The ends of the plastic scintillator bars behind them show that the chambers were not displaced by 35 mm, but this check is only good to about 10 mm.</p>"""),
("<td>30 to 40 mm below the drawn place</td><td>Well. Three chambers agree, and the difference between ¹²B and captures sets the range.</td>","<td>35 ± 3 mm below the drawn place</td><td>Well. Three chambers agree, and ¹²B and captures give the same height.</td>"),
("now 30 to 40 mm low. The earlier values used the drawn nose as the source of all tracks.</li>","now 35 ± 3 mm low. The earlier values used the drawn nose as the source of all tracks.</li>\n<li>Height from the two kinds of tracks: 30 to 32 mm from ¹²B and 38 to 40 mm from captures, now one height. The older fit allowed late tracks from captures in the nose, although the captures have ended by then, and it described the capture electrons with simulated ¹²B electrons. Both choices pushed the two results apart.</li>")])
p='results/capsule.json'; t=open(p,encoding='utf-8').read(); R=json.loads(t); r=[x for x in R if x['id']=='capsule-height'][0]
rep(p,[('"30 to 40 mm below the drawn place"','"35 ± 3 mm below the drawn place"'),('"drawn place (three chambers agree)"','"drawn place (three chambers agree; ¹²B and captures agree within 1.3 ± 1.0 mm)"')])
t=open(p,encoding='utf-8').read(); i=t.index('capsule-height'); j=t.index('rerun/ntof/holistic8/README.md',i); open(p,'w',encoding='utf-8').write(t[:j]+'rerun/ntof/holistic9 (role heights)'+t[j+len('rerun/ntof/holistic8/README.md'):])
