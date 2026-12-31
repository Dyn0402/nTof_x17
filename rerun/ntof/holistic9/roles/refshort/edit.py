import json
p='sections/21_activity.html'; s=open(p).read()
def R(a,b):
    global s
    assert s.count(a)==1,(s.count(a),a[:70]); s=s.replace(a,b)
R('The short one probably comes from the aluminium of the capsule*.','The short one probably comes from the aluminium of the capsule.')
R('<td>probably fast neutrons on the aluminium of the capsule*</td>','<td>probably fast neutrons on the aluminium of the capsule</td>')
R('Likely a sum of several nuclides, ²⁶ᵐAl first*','Likely a sum of several nuclides, ²⁶ᵐAl first')
R('that fast neutrons make in the capsule and its hanger*. They have the right shape, but both are too low.','that fast neutrons make in the capsule and its hanger. They have nearly the right shape, but both are too low.')
R('seen in the middle of the walls*</h4>','seen in the middle of the walls</h4>')
R('Activity made in the capsule agrees with the data. Photons that come up the beam pipe from the spallation target would scatter upwards, and this is excluded.','Activity made in the capsule agrees with the data. Photons that come up the beam pipe from the spallation target would scatter upwards. They cannot be the source, and at most about a quarter of the pulses can come from them (95 % confidence). The support plates alone are excluded as well.')
R('The best candidate is <b>²⁶ᵐAl</b>*.','The best candidate is <b>²⁶ᵐAl</b>.')
R('<p>The predicted amount depends on the model. INCL gives about 150 pulses, and Binary gives about 80 if we use the share of ²⁶ᵐAl from INCL. We measure 219 ± 27. We do not know of a measurement that tests the ²⁰F and ¹⁶N of INCL. The name is therefore likely, but it is not proven, and a part of the pulses stays unexplained.</p>',
 '<p>The predicted amount depends on the model. INCL gives about 190 pulses, and Binary gives about 100 if we use the share of ²⁶ᵐAl from INCL. A calculation without Geant4 models of the nuclear reaction gives about 100, with a range of 75 to 190. It uses measured cross sections where they exist and the evaluated library TENDL elsewhere. The share of ²⁶ᵐAl is its largest uncertainty, because the two measurements between 16 and 20 MeV differ by about a factor of two, and there is none above 20 MeV. TENDL also gives less ²⁰F and much less ¹⁶N than INCL.</p>\n<p>We measure 219 ± 27 pulses. The highest predictions agree with this, and the central one explains about half. The height does not prove the capsule either, because activity that is spread over the whole set-up would fit it as well. The name is therefore likely, but it is not proven.</p>')
R('<p>The place of the aluminium can explain it*. ','<p>The place of the aluminium can explain it, but this is not the only possibility. ')
a=s.index('The aluminium surfaces next to the walls need 2.1 times'); b=s.index('</p>',a)
s=s[:a]+'The aluminium surfaces next to the walls need about 1.9 times the ²⁸Al of Geant4, and everything else needs 0.5 to 0.8 times. The surfaces are the support plates, the hanger of the capsule, the window flanges and the wall plates. The first factor lies between 1.3 and 2.5, depending on which parts we count as surfaces. If the simulated efficiencies of the two detectors are correct, this describes the data much better than one factor. If their ratio may be wrong by 15 %, one common factor also describes the data acceptably, with 23 to 30 % fewer pulses in the plastics.</p>\n<p>We do not think that there are twice as many captures in the plates. The gas frames are at the same distance from the capsule and would need fewer captures than in Geant4. Electrons that leave the plates more easily than in the simulation, or an error of the simulated efficiency for photons, are more natural reasons. We cannot separate them.'+s[b:]
a=s.index('With the energies and the heights of both detectors, aluminium gives'); b=s.index('Aluminium is therefore not the reason',a)
s=s[:a]+'With the energies and the heights of both detectors, aluminium gives at most 1.3 times the early pulses of 3 to 7 MeV that Geant4 predicts for it (95 % confidence). With our standard errors the limit is 1.1, and 1.3 is the value with the largest errors that we consider reasonable. The best value is about 0.8. The limit assumes that Geant4 gives the correct share of captures between 1 and 20 ms, which is about 60 %. '+s[b:]
R('The factors 2.1 and 0.5 for ²⁸Al do not say why the simulation is wrong at these places.','The two factors for ²⁸Al do not say why the simulation is wrong, and they do not prove that the place of the aluminium is the reason.')
R('The refit of the two pauses, the origin of the short activity, the two places of the ²⁸Al and the limit of 1.2 are new and have not been checked. They carry a star.','The origin of the short activity, the two places of the ²⁸Al and the new limit on aluminium were also checked, and the check changed their numbers. The refit of the two pauses is new and has not been checked.')
R('old 45 to 80, new about 80 (Binary) to 150 (INCL)*. The short-lived state of ²⁶Al is now included.','old 45 to 80, then 80 to 150, new about 100 (Binary) to 190 (INCL). The short-lived state of ²⁶Al is now included, and the fibre around the capsule has its published thickness.')
R('Limit on aluminium: old 1.5, new 1.2*.','Limit on aluminium: old 1.5, then 1.2, new 1.3. The old limit is for captures near the set-up, the new one for the early pulses.</li><li>²⁸Al next to the walls: old 2.1 ± 0.1 times Geant4, new about 1.9 (1.3 to 2.5).')
R('A slow one with','A slow one with') if 'A slow one with' in s else None
open(p,'w').write(s); print('stars left:',s.count('*'))
import re; [print('  ',s[max(0,m.start()-90):m.start()+12].replace('\n',' ')) for m in re.finditer(r'\*',s)]
p='results/activity.json'; t=open(p).read(); L=t.split('\n'); out=[]
RF='$WORK_DATA/ntof_pass2/holistic9/refshort/FINDINGS.txt'
for l in L:
    if l.startswith('{'):
        c=l.endswith(','); d=json.loads(l.rstrip(','))
        if d['id']=='activity-r-al28place': d.update(value='about 1.9 (1.3 to 2.5) and 0.5 to 0.8',status='open',refereed=True,source=RF)
        if d['id']=='activity-r-allimit': d.update(value='at most 1.3 (95 %)',refereed=True,source=RF)
        if d['id']=='activity-r-shortorigin': d.update(value='about 100 (Binary) to 190 (INCL)',compare='219 ± 27 measured, 75 to 190 from cross sections',refereed=True,source=RF)
        l=json.dumps(d,ensure_ascii=False)+(',' if c else '')
    out.append(l)
open(p,'w').write('\n'.join(out)); json.load(open(p))
