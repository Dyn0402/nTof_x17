"""edit.py -- page edits of refcap10 (each text must match exactly once). 'dry' only checks."""
import re,sys,json
B='/home/dylan/PycharmProjects/nTof_x17/rerun/ntof/'; D={}; bad=0
def R(f,a,b):
    global bad
    s=D.setdefault(f,open(B+f,encoding='utf-8').read()); p=re.escape(a).replace('\\ ','[ \u00a0\u202f]'); c=len(re.findall(p,s))
    if c!=1: print('MATCHES',c,f,a[:90]); bad+=1; return
    D[f]=re.sub(p,lambda m:b,s)
c='results_page/sections/22_captures.html'; src='$WORK_DATA/ntof_pass2/holistic10/refcap10/FINDINGS.txt'
R(c,'The new calculation itself was made by one analysis only.','A second analysis repeated the new calculation with its own simulation. It found 1.83, 2.11 and 2.62, which agrees with the values above within 2 %.')
R(c,'We tested many explanations and found none that works. We therefore keep this as a stated limit.','The chambers also record about three times too many tracks that do not come from the capsule. We tested many explanations and found none that works. We therefore keep this as a stated limit.')
new='''<h3 id="captures-offtracks">The same excess in the tracks</h3>
<p>Photons from captures outside the capsule also make electrons in and around the chambers. These electrons give tracks that do not point back at the capsule. We counted the tracks that miss the capsule by more than 40 mm, between 3 and 16 ms after the flash, with the ³He capsule. We subtracted the ¹²B decays, the unrelated tracks, and the electrons from the capsule that scatter on their way.</p>
<div class="scroll"><table><thead><tr><th>Tracks past the capsule per full pulse, chambers A and C</th><th>Number</th></tr></thead><tbody>
<tr><td>Measured</td><td>7.4 ± 0.4</td></tr>
<tr><td>Geant4</td><td>2.3 ± 0.2</td></tr>
<tr><td><b>Data / Geant4</b></td><td><b>3.2 ± 0.6</b></td></tr></tbody></table></div>
<p>Two analyses counted these tracks and simulated them separately, and they agree. The excess follows the neutron captures in time. Scattered electrons from the capsule cannot explain it. We measured their number with the late ¹²B electrons, which all come from the capsule, and they are at most 0.7 of the 5 missing tracks.</p>
<p>The ratio agrees within its error with the ratio of 2.6 for the hard pulses. One common cause is therefore possible, but it is not shown. In the simulation these tracks start mostly within about 1.3 m of the capsule, and more than half of them come from captures in aluminium, for example in the frames of the chambers. The directions of the measured tracks do not point at one place. We could not repeat this comparison without a target or with B₄C.</p>

'''
R(c,'<h3 id="captures-tested">Explanations that we tested</h3>',new+'<h3 id="captures-tested">Explanations that we tested</h3>')
R(c,'It does not test captures in other places.','It does not test captures in other places, where the chambers see about three times too many tracks.')
R(c,'We do not know which nuclei make the missing hard pulses, and we do not know where they are.','We do not know which nuclei make the missing hard pulses and tracks, and we do not know where they are.')
R('results_page/sections/40_open.html','The unexplained part is 43 % without a target and 68 % with ³He.','The unexplained part is 43 % without a target and 68 % with ³He. Tracks that do not come from the capsule are also 3.2 ± 0.6 times more frequent than in the simulation.')
t='overview_2026-12-27/template.html'
R(t,'This last step was made by one analysis only.','A second analysis repeated this last step and agrees within 2 %.')
j='results_page/results/captures.json'; L=json.load(open(B+j,encoding='utf-8'))
for r in L:
    if r['id'].startswith('captures-hard-'): r['refereed']=True; r['source']=src
i=[r['id'] for r in L].index('captures-missing')
if 'captures-offtracks' not in [r['id'] for r in L]: L.insert(i,dict(id='captures-offtracks',quantity='Tracks that do not come from the capsule, ³He, 3 to 16 ms, data / Geant4',value='3.2 ± 0.3 (statistical) ± 0.5 (systematic)',compare='1',status='limit',kind='measured',refereed=True,source=src,anchor='captures-offtracks',ratio=[3.2,2.6,3.8],quantity_short='Tracks past the capsule, ³He'))
D[j]=json.dumps(L,ensure_ascii=False,indent=1)+('\n' if open(B+j,encoding='utf-8').read().endswith('\n') else '')
print('bad',bad)
if not bad and 'dry' not in sys.argv: [open(B+f,'w',encoding='utf-8').write(s) for f,s in D.items()]; print('written',list(D))
