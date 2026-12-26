"""mkfind.py -- writes the second-track part (S) on top of FINDINGS.txt from the csv files of second.py; the earlier part is kept below unchanged"""
import pandas as pd,re
f=lambda p,t='':pd.read_csv(f'second_{p}{t}_sum.csv').set_index(['model','arm']); C,L,H,W=(f(p) for p in ('10.9_7','10_4.5','12_6','wide')); r=lambda s,m,a:'%.2f'%s.loc[(m,a)].ratio; q=lambda s,m,a:'%.2f +- %.2f'%(s.loc[(m,a)].ratio,s.loc[(m,a)].err)
M=pd.read_csv('second_10.9_7_models.csv').set_index('model'); chi=lambda m:'%.1f/%d'%(M.chi2[m],M.ndf[m]); par=lambda m:M.par[m].strip('[]')+' +- '+M.err[m].strip('[]'); g=open('log/second_10.9_7.log').read(); dg={(v,a):dict(re.findall(r"'(\w+)': ([\d.]+)",x)) for v,a,x in re.findall(r'^(normal|heavy) (A|C) (\{.*\})',g,re.M)}; ex={a:C.loc[('normal',a)].expected for a in 'AC'}; rel=lambda a,k:'%.1f'%(100*float(dg['normal',a][k])/ex[a])
air='normal + x times more second electrons born in air'; n1,h1='normal x one common factor','wrap 1.6 x, x one common factor'
T=f"""role geant, FINAL, 26 December 2026.  Folder /media/ucla/work/ntof_pass2/holistic2/geant .
PART S (new): second tracks and pose closure with b12prod (32e6 decays) and b12heavy (8e6), plus the test jobs.  PART 1-6 (below): PIXE, preparation of the samples, 12B outside the capsule; unchanged.
Data: csecond's table, runs >= 84, own-arm trigger, 25-76 ms, f < 0.85.  Offset = place of the beam-pipe AXIS from the capsule axis (dx, dz) in mm.  Errors of ratios hold everything known; the error of the offset is separate.

S1. ANSWER
 1. At the central offset (10.9, 7.0) the data have more second tracks than the 12B simulation: data / simulation = {q(C,'normal','A')} (A) and {q(C,'normal','C')} (C).
 2. The two chambers agree with each other: C/A = {q(C,'normal','C/A')}.  Nothing special in C is left.  The excess is common to both, about 30 %.
 3. The offset moves these numbers little.  (10, 4.5): {r(L,'normal','A')}, {r(L,'normal','C')}, C/A {r(L,'normal','C/A')}.  (12, 6): {r(H,'normal','A')}, {r(H,'normal','C')}, {r(H,'normal','C/A')}.  A beam 1.2 x wider at (15.2, 10.2): {r(W,'normal','A')}, {r(W,'normal','C')}, {r(W,'normal','C/A')}.
 4. A capsule wrap 1.6 x heavier gives {q(C,'heavy','A')} (A) and {q(C,'heavy','C')} (C).  It adds 6.6 +- 3.4 % true pairs beyond 24 mm, where the data ask for about 30 %.  It is not the cause by itself.
 5. The dependence on the separation does not name the cause.  One common factor describes it ({chi(n1)}, factor {par(n1)}).  More electrons born in the air between capsule and chamber describe it equally well ({chi(air)}, {par(air)} times the present number in addition).
    csecond's preference for the air (E3) is therefore not confirmed with the larger sample.
 6. K X-rays from the electrons add at most 3 % (A) and nothing measurable in C once they are scaled to the point-like tracks seen in the data.  Without this scaling they would add 8 % (A) and 4 % (C) and lower the ratios to about 1.18 and 1.27.
 7. The weights place the pipe axis, not the centroid.  yield's error is not in them.
 8. The pose fit of ref_yield stops too early and gives dx 1-2.5 mm too small on simulated tracks.  With a smooth model and statistical weights the closure returns the true offset within 1.3 mm, if the beam width is right.
    With the weights used for the data (they hold the assumed systematic errors) tracks alone return dx within 2.1 mm and dz within 0.4 mm; tracks + arm rates are within 0.4 mm.
 9. The data then give (11.6 +- 1.6, 7.9 +- 1.3) from tracks and arm rates.  The adopted (10.9 +- 1.7, 7.0 +- 1.5) stands.
10. The tracks cannot measure the beam width.  If the beam were 1.2 x wider, the offset would be about (15, 10).  The second-track ratios would change by about 0.02 at most.

S2. TABLE: what | size +- error | status | consequence | script
 S-1 centroid of my beam density from its origin | (-3.46, +0.17) mm, pose-fit density (-3.47, +0.16) | established | the offset is that of the pipe axis | b12/axischeck.py
 S-2 true second-electron fraction, normal wrap, (10.9,7.0) | A 0.562 +- 0.009, C 0.704 +- 0.010 % (csecond 0.536, 0.682 +- 0.015) | established (simulation) | (10,4.5) 0.574, 0.682; (12,6) 0.568, 0.699; wide beam 0.560, 0.713 | truth2.py, addwide.py
 S-3 the same, wrap 1.6 x | A 0.577 +- 0.019, C 0.727 +- 0.022 % | established (simulation) | heavy / normal beyond 24 mm: A 1.064 +- 0.052, C 1.066 +- 0.044 | truth2.py
 S-4 data / simulation, normal wrap | A {q(C,'normal','A')}, C {q(C,'normal','C')}, C/A {q(C,'normal','C/A')} | established as an excess; cause open | - | second.py
 S-5 data / simulation, wrap 1.6 x | A {q(C,'heavy','A')}, C {q(C,'heavy','C')}, C/A {q(C,'heavy','C/A')} | established | wrap mass explains about a quarter of the excess at 1.6 x | second.py
 S-6 chi2, 14 bins of separation, nothing free | normal {chi('normal wrap, nothing free')}, wrap 1.6 x {chi('wrap 1.6 x, nothing free')} | established | both rejected as they stand | second.py
 S-7 chi2 with one free number | normal x factor {chi(n1)} ({par(n1)}); wrap x factor {chi(h1)} ({par(h1)}); more from the air {chi(air)} | open | shapes do not separate the causes.  "More from the wrap" {chi('normal + x times more second electrons born in wrap')}, "from the chamber" {chi('normal + x times more second electrons born in chamber')} | second.py
 S-8 errors of the prediction, percent (A, C) | digitised sample {rel('A','digi')}, {rel('C','digi')}; response real/digitised {rel('A','factor')}, {rel('C','factor')}; true pairs {rel('A','truth')}, {rel('C','truth')}; plastic-born 2.9; edges 1.2, 1.7; random tracks of the data 3.5, 1.6 | established | I stopped digitising: C reaches the target of 2 %, A just misses it.  More events of A would change the total error only from {100*C.loc[('normal','A')].err/C.loc[('normal','A')].ratio:.1f} to about {100*C.loc[('normal','A')].err/C.loc[('normal','A')].ratio-.1:.1f} % | second.py
 S-9 old against new digitised pairs | NEWOLD | established | may be pooled.  The same 240 events with the same seeds in both programs: 1.010 +- 0.010 | poolcheck.py, samecheck.py
 S-10 point-like second tracks (f >= 0.85), data / simulated X-rays | XPT | open | the simulation with K X-rays makes more of them than the data show; the scale is used in line 6 | second.py
 S-11 closure of the pose fit as delivered by ref_yield | true dx 10.9 -> 8.0 to 10.0 (9 fits, matched model), depends on the start point; 7.2 and 7.5 when the angle spread is left out | established | its dx is 1-2.5 mm low; dz has no bias (+-0.9) | pose/clos.py, run_clos*.py
 S-12 closure with the smooth model, right width | (10.9,7.0) -> (11.1,6.4); (10,4.5) -> (9.7,3.8); (12,6) -> (12.9,5.4); (6,0), own Geant4 points -> (4.7,0.2); errors +-0.7-1.5.  With the data's weights (13.0,7.2), (10.9,4.3), (13.3,5.6), (4.2,0.0), errors +-1-2.4; tracks + rates (10.5,6.8) | established | the 1 mm test is passed in dz; in dx only with statistical weights (three of four) or with the rates | pose/emu.py, emuclos.py, emudata.py
 S-13 closure, true beam 1.2 x wider, fit assumes 1.0 | (6.8,4.4) for tracks, (7.5,5.1) with rates, true (10.9,7.0) | established | bias -3 to -4 mm in dx, -2 to -2.6 in dz | pose/emuclos.py
 S-14 beam width free | closure: true 1.0 returned as 1.27 +- 0.21, dx too large by 5 mm; data 1.07 +- 0.17 | established | width and offset are degenerate, the width is not measured | pose/emuclos.py, emudata.py
 S-15 data, smooth model from 30e6 decays | tracks (10.2 +- 2.2, 7.1 +- 1.6), chi2 15/34; tracks + arm rates (11.6 +- 1.6, 7.9 +- 1.3), 18/38; at width 1.2 (14.7, 10.1), 18/38 | likely | confirms the adopted offset for the nominal width | pose/emudata.py all

S3. FIGURE
 fig_second_tracks_final.png  Left: data / simulation for A, C and C/A, normal and heavier wrap, and other beam places.  Middle and right: second tracks against the distance of the two tracks.
                              Both chambers lie above the simulation by a similar factor at 24-180 mm.  The heavier wrap closes only a small part of the gap.

S4. OPEN, and what decides it
 - Cause of the common excess.  The data and these samples cannot tell a general factor from extra light material before the chamber.  A Geant4 sample with such material would only show what is possible, not what was there.
 - The real/digitised response and the 2.9 % for plastic-born electrons are now as large as the statistics.  More decays do not help.
 - S-10: why the simulation makes more point-like tracks than the data have.
 - The beam width at the capsule.  It needs an input from outside the tracks (the EAR2 profile measurement).

S5. REBUILD (cd geant; . ./env.sh)
 fetch: ~/.venvs/xrd/bin/python fetch.py small b12prod sim/prod . ; ... steps b12prod sim/prod 'k_0(0[0-9]|1[0-5])' ; heavy: small b12heavy sim/heavy .
 $PY truth2.py normal ; $PY truth2.py heavy ; $PY addwide.py ; $PY resp_old.py ; $PY sel3.py ; $PY digi3.py A 3 ; $PY digi3.py C 3 ; $PY ana3.py ; $PY second.py 10.9_7 (10_4.5, 12_6, wide) ; $PY figsec.py ; $PY mkfind.py
 pose: cd pose; . ./env.sh; simtrk2.py ; emu.py half 0 18 5 ; emu.py all 0 30 6 ; emuclos.py ; emudata.py all
 pose/emufit.py is the replacement for the minimiser of ref_yield/posefit.py.

S6. NOT DONE, AND LIMITS
 - The heavy wrap was not digitised.  The response is taken by true separation from the normal wrap.
 - Digitised: pairs and X-ray events of 22e6 decays (NDIG).  The events with a second electron outside |tan| 0.5 come from last round's sample.
 - The digitised events of last round and csecond's response factor are inputs; I did not repeat the overlays.
 - The closure uses one independent half (12e6 decays), one draw per place.  The fits at different places share these events.
 - The chi2 values use the full covariance, but the overlay factors per separation bin are taken as independent.
 - The search tried 12 fits (2 with nothing free, 10 with one or two free numbers).  None was fixed before looking at csecond's shape.
 - For less than two minutes seven processes ran instead of six.
"""
import subprocess,sys,ast
pc=subprocess.run([sys.executable,'poolcheck.py'],capture_output=True,text=True).stdout; z=re.findall(r'new/old folded ([\d.]+ \+- [\d.]+)',pc); T=T.replace('NEWOLD',f'A {z[0]}, C {z[1]}'); x=re.findall(r'simulation = (-?[\d.]+ \+- [\d.]+)',g); T=T.replace('XPT',f'A {x[0]}, C {x[1]}'); nd={a:len(pd.read_parquet(f'dig/new_events_{a}.parquet')) for a in 'AC'}; T=T.replace('NDIG',f'{nd["A"]} events in A, {nd["C"]} in C')
open('FINDINGS.txt','w').write(T+'\n'+'='*120+'\nPARTS 1-6, written before the production\n'+open('log/FINDINGS_before_second.txt').read())
