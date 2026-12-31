import json,re
N='\u00a0'; nb=lambda t:re.sub(r'(?<=\d) (?=(ms|MeV|%|±))',N,re.sub(r'(?<=±) (?=\d)',N,t))
def rep(f,L,nbsp=True):
    s=open(f,encoding='utf-8').read()
    for a,b in L:
        p='[ \u00a0\u202f]'.join(re.escape(x) for x in a.split(' ')); n=len(re.findall(p,s)); assert n==1,(f,n,a[:70]); s=re.sub(p,lambda m:nb(b) if nbsp else b,s)
    return f,s
O=[]
O.append(rep('sections/20_b12.html',[
('The line is the fitted exponential. The fit has χ² = 69 for 55 degrees of freedom.','The line is the fitted exponential. The figure shows our earlier fit, with a half-life of 20.25 ms. It has χ² = 69 for 55 degrees of freedom.'),
('<p>The result is a half-life of <b>20.25 ± 0.21 ms</b>. The evaluated value is 20.20 ± 0.02 ms. A referee of the analysis confirmed the result. It does not depend on the start of the fit. Starts between 16 and 32 ms give 20.15 to 20.25 ms.</p>',
 '<p>The result is a half-life of <b>20.40 ± 0.20 ms</b>. The evaluated value is 20.20 ± 0.02 ms, which is one standard deviation lower. The value comes from the referee of the analysis, who wrote a separate fit. Starts between 14 and 32 ms give 20.29 to 20.43 ms. Our earlier result was 20.25 ± 0.21 ms.</p>'),
('<h4>Four other analyses agree with the adopted value within the errors</h4>','<h4>Five other analyses agree with the adopted value within the errors</h4>'),
('<figcaption>The new background levels are explained below.','<figcaption>The first two rows use the new background levels, which are explained below.'),
('<h3 id="b12-life-new">A newer fit gives 20.52 ± 0.23 ms</h3>','<h3 id="b12-life-new">Why the value moved from 20.25 to 20.40 ms</h3>'),
('<p>We repeated the fit with two better background levels. This newer value is not refereed yet, so 20.25 ms stays the main number. The selection and the method are the same. Two constants changed.</p>','<p>Two background levels were improved, and the referee checked both. The selection of the triggers is the same.</p>'),
('is now 9.8 ± 1.4 triggers per second after a pulse, and not 11.3. This raises the half-life by 0.10 ms.','is now 10.2 ± 1.3 triggers per second after a pulse, and not 11.3. A smaller ⁸Li part raises the half-life.'),
('With the correct history the rate is higher, and the half-life rises by another 0.17 ms.','With the correct history the rate is 5.3 per second and not 3.5, without ⁸Li. The referee found the same level in a second way, from the last part of the normal beam times and without a model of the earlier pulses.'),
('<p>The new value is 1.4 standard deviations above the evaluated one. We kept the fitted value hidden behind a random offset until all checks were done. The four arms, and strong and weak pulses, agree within the errors. The start at 20 ms, which we had fixed before, gives the highest value. Starts between 16 and 32 ms give 20.34 to 20.52 ms.</p>',
 '<p>Together the two changes raise the half-life by 0.20 ms in the fit of the referee. A first fit with the new levels gave 20.52 ± 0.23 ms. With the same levels the two fits differ by 0.09 ms for the start at 20 ms, and by at most 0.06 ms for later and earlier starts. At 20 ms the data hardly separate the half-life from a slow change of the capture spectrum. The four arms, and strong and weak pulses, agree within the errors. Fits that start between 25 and 40 ms and describe the captures with a power law give 20.29 to 20.41 ms.</p>'),
('The hidden offset of the newer fit is only a weak protection, because the method and the effect of the ⁸Li part were known before.','The two newer fits were hidden behind a random offset until their checks were done. This is only a weak protection, because the method and the effect of the ⁸Li part were known before.'),
('<summary>Error budget of the half-life</summary><div class="scroll">','<summary>Error budget of the half-life</summary><p>The first table belongs to the earlier fit.</p><div class="scroll">'),
('<p>The fit used a ⁸Li part of 11.3 triggers per second after a pulse. The later analysis of ⁸Li gives 10.0 ± 1.5. We repeated the fit with this number and found 20.34 ms, a shift of less than half of the error.</p>',''),
('<p>The error budget of the newer fit is given below. The parts together give 0.23 ms.</p>','<p>The error budget of the adopted fit is given below. The fit itself gives 0.18 ms. With the gain, the start of the fit and the choice of activities the error is 0.20 ms. The parts are correlated, so they do not add up exactly.</p>'),
('Source, newer fit','Source, adopted fit'),
('<td>Size of the ⁸Li part</td><td>0.14</td>','<td>Size of the ⁸Li part</td><td>0.09</td></tr><tr><td>Share of ⁸Li in the low-energy triggers</td><td>0.08</td>'),
('<td>Change of the capture spectrum with time</td><td>0.15</td>','<td>Change of the capture spectrum with time</td><td>0.07</td>'),
('<td>Counting</td><td>0.03</td>','<td>Counting, from random selections of the runs</td><td>0.07</td></tr><tr><td>Start of the fit</td><td>0.05</td>'),
('its gain for cosmic muons is 11.5 ± 1.2 % higher than in the runs without beam, so too few muons were subtracted.','its gain for cosmic muons is 11 ± 1 % higher than in the runs without beam, so too few muons were subtracted. In times without a proton pulse during the same runs, the gain is lower again. The gain of C1 therefore follows the load by the beam, and we do not know the cause. The energy scale has a separate gain for runs without beam, so the energies on this page do not change.'),
('new 20.25 ± 0.21 ms. The capture tail is now measured and not described by a power law.','then 20.25 ± 0.21 ms, new 20.40 ± 0.20 ms. The capture tail is now measured and not described by a power law. The last step comes from two background levels.')]))
O.append(rep('sections/21_activity.html',[('<td>20.25 ± 0.21 ms</td><td>20.20 ms</td>','<td>20.40 ± 0.20 ms</td><td>20.20 ms</td>')]))
O.append(rep('results/b12.json',[('"value":"20.25 ± 0.21 ms (not blind)"','"value":"20.40 ± 0.20 ms (not blind)"'),('"source":"$WORK_DATA/ntof_pass2/holistic4/ref4c/FINDINGS.txt","anchor":"b12-life","ratio":[1.002,0.992,1.013]','"source":"$WORK_DATA/ntof_pass2/holistic9/reflife/FINDINGS.txt","anchor":"b12-life","ratio":[1.010,1.000,1.020]'),
('"quantity":"The same with new background levels (not refereed)","value":"20.52 ± 0.23 ms (not blind)"','"quantity":"The same, two earlier fits","value":"20.25 ± 0.21 ms and 20.52 ± 0.23 ms (not blind)"'),
('"kind":"measured","refereed":false,"source":"$WORK_DATA/ntof_pass2/holistic9/life9/FINDINGS.txt"','"kind":"measured","refereed":true,"source":"$WORK_DATA/ntof_pass2/holistic4/ref4c/FINDINGS.txt, $WORK_DATA/ntof_pass2/holistic9/life9/FINDINGS.txt"')],nbsp=False))
for f,s in O:
    if f.endswith('json'): json.loads(s)
D=json.load(open('data/b12.json')); r=D['halflife']['rows']; assert len(r)==5
r[0].update(name='Before, old background levels',color='b12'); r[1]['name']='New background levels, first fit'; D['halflife']['rows']=[dict(name='Adopted: new levels, fit of the referee',v=20.40,lo=20.20,hi=20.60,label='20.40 ± 0.20 ms',color='ink'),r[1],r[0]]+r[2:]
for f,s in O: open(f,'w',encoding='utf-8').write(s)
json.dump(D,open('data/b12.json','w'),separators=(',',':'),ensure_ascii=False); print('ok')
