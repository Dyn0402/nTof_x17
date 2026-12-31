"""edit2.py -- the December overview page (template.html + export_30dec.py). Search ignores the kind of space; new text gets the spaces of the page."""
import re,sys
B='/home/dylan/PycharmProjects/nTof_x17/rerun/ntof/overview_2026-12-27/'; f=B+'template.html'; s=open(f,encoding='utf-8').read()
def R(a,b,n=1):
    global s
    p=re.escape(a).replace('\\ ','[ \u00a0\u202f]'); c=len(re.findall(p,s))
    if c!=n: print('NOT',n,'BUT',c,a[:80]); sys.exit(1)
    b=re.sub(r'(?<=[\d.]) ± (?=\d)','\u00a0±\u00a0',b) if '["' not in b else b; b=re.sub(r'(?<=\d) (?=(ms|MeV)\b)','\u00a0',b) if '["' not in b else b; s=re.sub(p,lambda m:b,s)
R('see 1.6 to 2.4 times more pulses of 3 to 7 MeV than Geant4 gives','see 2.0 to 2.8 times as many pulses of 3 to 7 MeV as Geant4 gives')
R('<td class="n">about 10 (all captures)</td><td class="n">1.6 to 2.4 (3–7 MeV)</td><td>The simulation now has the hall and no sheet, and the energy scale is corrected.','<td class="n">about 10 (all captures), then 1.6 to 2.4</td><td class="n">2.0 to 2.8 (3–7 MeV)</td><td>The simulation now has the hall and no sheet, and the energy scale is corrected. The last step is a new version of Geant4 with the new place of the beam (31 December).')
R('<td class="n">0.31</td><td class="n">0.363 ± 0.056</td><td>Axes and height of the beam file, and the scattering of neutrons in the carbon fibre.</td>','<td class="n">0.31, then 0.363</td><td class="n">0.34 ± 0.05</td><td>Axes and height of the beam file, the scattering of neutrons in the carbon fibre, and then the bound hydrogen in the resin.</td>')
R('absorbs 0.363 ± 0.056 of the slow neutrons','absorbs 0.34 ± 0.05 of the slow neutrons'); R('captures 6690 ± 1020 neutrons','captures 6400 ± 950 neutrons')
R('<td>about 0.9, then 1.55, 1.54, 1.3</td><td class="n">1.10 ± 0.22</td><td>The first value used a wrong efficiency. The last steps are the height and the axes of the beam file.</td>','<td>about 0.9, then 1.55, 1.54, 1.3, 1.10</td><td class="n">1.15 ± 0.23</td><td>The first value used a wrong efficiency. Later steps are the height and the axes of the beam file, and then the bound hydrogen in the resin.</td>')
R('The average over all captures is 1.10 ± 0.22.','The average over all captures is 1.15 ± 0.23.')
R('["Capture tracks, capsule",1.10,.88,1.32,"✓ 1.10 ± 0.22"','["Capture tracks, capsule",1.15,.92,1.38,"✓ 1.15 ± 0.23"')
R('<td>0.70 ± 0.05 (plastics)<br>','<td>0.77 ± 0.06 (plastics)<br>')
R('gives 0.70 ± 0.05 for the plastics and 1.00 ± 0.08 for the walls.','gives 0.70 ± 0.05 for the plastics and 1.00 ± 0.08 for the walls. With the new simulation of the hall, of 31 December, these numbers are 0.77 ± 0.06 and 1.00 ± 0.08.')
R('The plastics see 0.70 and the walls 1.00 of the prediction','The plastics see 0.77 and the walls 1.00 of the prediction')
R('["²⁸Al in the plastics",.70,.65,.75,"✕ 0.70 ± 0.05"','["²⁸Al in the plastics",.77,.71,.83,"✕ 0.77 ± 0.06"')
R('["Early pulses, no target",1.58,1.47,1.69,"✕ 1.58 ± 0.11"','["Early pulses, no target",1.97,1.82,2.12,"✕ 1.97 ± 0.15"')
R('["Early pulses, ³He",2.4,2.3,2.5,"✕ 2.4 (2.3–2.5)",P,"3 to 7 MeV in the plastics, 1 to 20 ms, partly scaled"','["Early pulses, ³He",2.83,2.61,3.05,"✕ 2.83 ± 0.22",P,"3 to 7 MeV in the plastics, 1 to 20 ms"')
R('It is 1.58 ± 0.11 without a target and 2.08 ± 0.13 with the B₄C disc, for 1 to 20 ms together. For ³He the figure shows the values of 29 December, with an average of 2.19. The corrected beam raises this to about 2.4 (2.3 to 2.5). This last step was scaled and not simulated again.','It is 1.97 ± 0.15 without a target, 2.27 ± 0.19 with the B₄C disc and 2.83 ± 0.22 with ³He, for 1 to 20 ms together. The simulation is the one of 31 December, with the corrected beam. Its photon energies were corrected by one analysis only, so these values have not been checked.')
R('Between 45 and 70 % of the pulses have no known source, with errors of 7 to 11 %.','Between 46 and 71 % of the pulses have no known source, with errors of 6 to 11 %.')
R('A second analysis confirmed the unexplained part on 31 December.','A second analysis confirmed the unexplained part with the older simulation. The new simulation gives nearly the same shares.')
R('limits the early pulses from aluminium to 1.3 times Geant4.','limits the early pulses from aluminium to 1.4 times Geant4.')
R('Between 45 and 70 % of the pulses of 3 to 7 MeV','Between 46 and 71 % of the pulses of 3 to 7 MeV')
R('about 250 neutrons were captured in ³He','about 240 neutrons were captured in ³He'); R('made about 1.2 internal pairs','made about 1.1 internal pairs')
R('251,"about 250",0],["Internal pairs made",1.17,"about 1.2",0]','237,"about 240",0],["Internal pairs made",1.11,"about 1.1",0]')
R('["No target",274,26,30,44],["B₄C disc",400,15,25,60],["³He capsule",1211,13,17,70]','["No target",274,25,29,46],["B₄C disc",400,15,25,60],["³He capsule",1211,14,15,71]')
R('yl:"data / Geant4",h:330,x:[1,20],y:[0,3.2]','yl:"data / Geant4",h:330,x:[1,20],y:[0,3.6]')
g=B+'export_30dec.py'; e=open(g,encoding='utf-8').read()
for a,b in (("(holistic5/slow/final.csv, lead at the beam edge); caps = capsule capture tracks, data / Geant4 (holistic8/verify/w/comb.csv, primary case).","(since 31 December: holistic10/refroom10/hard_time.csv, ROOM1231); caps = capsule capture tracks, data / Geant4 (holistic8/verify/w/comb.csv, primary case, times BOUND: fewer captures with bound hydrogen, holistic10/refroom10)."),
 ("f = pd.read_csv(W + 'holistic5/slow/final.csv'); f = f[(f.edge == 'lead') & (f.win == 'hard')].set_index('per')\n","f = pd.read_csv(W + 'holistic10/refroom10/hard_time.csv'); BOUND = [1.045, 1.058, 1.039, 1.043, 1.044, 1.049]\n"),
 ("T = [1.0, 1.6, 2.4, 3.6, 5, 7, 9, 11, 14, 20]  # holistic5/slow/delay.py: T","T = [1.0, 1.6, 2.5, 3.6, 5, 7, 9, 11, 14, 20]"),
 ("[float(x) for x in f.bins[p].split()]","f[f.target == p].ratio.round(2).tolist()"),
 ("r=[round(c[f'r{b}'], 3) for b in B[:-1]], e=[round(c[f'e{b}'], 3) for b in B[:-1]]","r=[round(c[f'r{b}'] * k, 3) for b, k in zip(B[:-1], BOUND)], e=[round(c[f'e{b}'] * k, 3) for b, k in zip(B[:-1], BOUND)]")):
    assert e.count(a)==1,a[:60]; e=e.replace(a,b)
if 'dry' not in sys.argv: open(f,'w',encoding='utf-8').write(s); open(g,'w',encoding='utf-8').write(e)
print('ok')
