"""edit.py -- page edits of gamma10 (each text must match exactly once; kind of space ignored). 'dry' only checks."""
import re,sys
B='/home/dylan/PycharmProjects/nTof_x17/rerun/ntof/'; D={}; bad=0
def R(f,a,b):
    global bad
    s=D.setdefault(f,open(B+f,encoding='utf-8').read()); p=re.escape(a).replace('\\ ','[ \u00a0\u202f]'); c=len(re.findall(p,s))
    if c!=1: print('MATCHES',c,f,a[:90]); bad+=1; return
    D[f]=re.sub(p,lambda m:b,s)
P='results_page/'; S=P+'sections/'; c=S+'22_captures.html'
R(S+'00_overview.html','see 2.0 to 2.8 times','see 1.9 to 2.6 times')
R(c,'<td>79</td><td>103</td><td>186</td>','<td>87</td><td>118</td><td>221</td>')
R(c,'<b>125 ± 30</b></td><td><b>238 ± 37</b></td><td><b>856 ± 75</b>','<b>117 ± 32</b></td><td><b>223 ± 41</b></td><td><b>821 ± 83</b>')
R(c,'<td>46 ± 11 %</td><td>60 ± 9 %</td><td>71 ± 6 %</td>','<td>43 ± 11 %</td><td>56 ± 10 %</td><td>68 ± 6 %</td>')
R(c,'is 2.4 to 3.6 standard deviations','is 2.2 to 3.5 standard deviations'); R(c,'49, 56 and 65 % of the pulses are not explained','46, 52 and 62 % of the pulses are not explained')
R(c,'Two analyses counted the simulated pulses and agree. The last correction, for the photon energies in the new version of Geant4, was made by one of them only and has not been checked*. With the correction for the old version, the three ratios would be 1.74, 2.03 and 2.54, and the shares 40, 55 and 67 %. A direct comparison of the two versions could not decide between the two corrections. The lines marked with * in the table of explanations have not been checked in this way.','Two analyses counted the simulated pulses and agree. Geant4 does not emit the right photon energies after a capture. We therefore simulated photons with the measured energies, starting from the places of the captures in the simulation of the hall. This third analysis replaces two tables of weights, which disagreed with each other. They gave ratios of 1.74, 2.03 and 2.54, and of 1.97, 2.27 and 2.83. The new values lie between them. With two other collections of capture photons the ratios are higher by 1 to 7 %. The lines marked with * in the table of explanations have not been checked by a second analysis.')
R(c,'an error of 5 % for the simulated photon energies*.','an error of 5 % for the photon energies.')
R(c,'The number of missing pulses changed by less than 3 %, so they still hold.','The number of missing pulses changed by less than 7 %, so they still hold.')
R(c,'about 40, 49 and 57 % of the pulses are not explained','about 37, 45 and 54 % of the pulses are not explained')
R(c,'This changes the count by 2 to 5 % for the version that we use now*.','This raises the count by 9 to 14 % for the version that we use now. The values above contain this correction.')
R(c,'the ratios become 2.59, 2.80 and 3.09','the ratios become 2.37, 2.51 and 2.82')
R(c,'were 2.0 to 2.8 times more frequent','were 1.9 to 2.6 times more frequent')
R(c,'then 1.58 / 2.08 / about 2.4, now 1.97 / 2.27 / 2.83. The energy scale, the lead, the position of the beam and the version of Geant4 changed. The photon energies of the new version need another correction than those of the old one.','then 1.58 / 2.08 / about 2.4, then 1.97 / 2.27 / 2.83, now 1.86 / 2.09 / 2.62. The energy scale, the lead, the position of the beam and the version of Geant4 changed. The last step replaces the weights for the photon energies by a direct simulation with measured energies.')
R(c,'old 45, 60 and 70 %, new 46, 60 and 71 %. A flux correction that had been applied twice is now applied once, and the simulation is new. The two changes nearly cancel.','old 45, 60 and 70 %, new 43, 56 and 68 %. A flux correction that had been applied twice is now applied once, and the simulation is new.')
R(S+'30_targets.html','The ratio is 2.0 without target, 2.3 with B₄C and 2.8 with ³He.','The ratio is 1.9 without target, 2.1 with B₄C and 2.6 with ³He.')
R(S+'40_open.html','2.0 to 2.8 times the simulation','1.9 to 2.6 times the simulation'); R(S+'40_open.html','is 46 % without a target and 71 % with ³He','is 43 % without a target and 68 % with ³He')
h=S+'41_history.html'
R(h,'The new version emits other photon energies after a capture, so our correction for them had to be made again.','The new version emits other photon energies after a capture, and neither version emits the right ones. We therefore simulated these photons again with their measured energies.')
R(h,'2.0 to 2.8 (3 to 7 MeV)','1.9 to 2.6 (3 to 7 MeV)'); R(h,'the new version of Geant4 with its own correction of the photon energies.','the new version of Geant4 with measured photon energies.')
j=P+'results/captures.json'
for old,new in (('1.97 ± 0.08 (statistical) ± 0.13','1.86 ± 0.08 (statistical) ± 0.13'),('2.27 ± 0.08 (statistical) ± 0.17','2.09 ± 0.08 (statistical) ± 0.13'),('2.83 ± 0.07 (statistical) ± 0.21','2.62 ± 0.07 (statistical) ± 0.12'),('1.97,\n   1.82,\n   2.12','1.86,\n   1.71,\n   2.01'),('2.27,\n   2.08,\n   2.46','2.09,\n   1.93,\n   2.25'),('2.83,\n   2.61,\n   3.05','2.62,\n   2.48,\n   2.76'),('46 ± 11 % (no target), 60 ± 9 % (B₄C), 71 ± 6 % (³He)','43 ± 11 % (no target), 56 ± 10 % (B₄C), 68 ± 6 % (³He)')): R(j,old,new)
D[j]=re.sub(r'("id": "captures-(?:hard-\w+|missing)".*?holistic10/)refroom10',r'\1gamma10',D[j],flags=re.S)
x=P+'export_captures.py'
R(x,'with photon weights made for 11.4.3, holistic10/refroom10/hard_time.csv','with measured capture photons, holistic10/gamma10/hard_time.csv'); R(x,"W + 'holistic10/refroom10/hard_time.csv'","W + 'holistic10/gamma10/hard_time.csv'"); R(x,'# 5. main ratios: holistic10/refroom10 (','# 5. main ratios: holistic10/gamma10 (')
R(x,"v=1.97, lo=1.82, hi=2.12, color='limit', label='1.97'","v=1.86, lo=1.71, hi=2.01, color='limit', label='1.86'"); R(x,"v=2.27, lo=2.08, hi=2.46, color='limit', label='2.27'","v=2.09, lo=1.93, hi=2.25, color='limit', label='2.09'"); R(x,"v=2.83, lo=2.61, hi=3.05, color='limit', label='2.83'","v=2.62, lo=2.48, hi=2.76, color='limit', label='2.62'")
t='overview_2026-12-27/template.html'
R(t,'see 2.0 to 2.8 times','see 1.9 to 2.6 times'); R(t,'<td class="n">2.0 to 2.8 (3–7 MeV)</td>','<td class="n">1.9 to 2.6 (3–7 MeV)</td>'); R(t,'The last step is a new version of Geant4 with the new place of the beam (31 December).','The last step is a new version of Geant4 with the new place of the beam and measured photon energies (31 December).')
R(t,'It is 1.97 ± 0.15 without a target, 2.27 ± 0.19 with the B₄C disc and 2.83 ± 0.22 with ³He,','It is 1.86\u00a0±\u00a00.15 without a target, 2.09\u00a0±\u00a00.16 with the B₄C disc and 2.62\u00a0±\u00a00.14 with ³He,')
R(t,'Its photon energies were corrected by one analysis only, so these values have not been checked.','Geant4 does not emit the right photon energies after a capture, so we simulated these photons with their measured energies.')
R(t,'Between 46 and 71 % of the pulses have no known source, with errors of 6 to 11 %.','Between 43 and 68 % of the pulses have no known source, with errors of 6 to 11 %.'); R(t,'Between 46 and 71 % of the pulses of 3 to 7 MeV','Between 43 and 68 % of the pulses of 3 to 7 MeV')
R(t,'["Early pulses, no target",1.97,1.82,2.12,"✕ 1.97 ± 0.15"','["Early pulses, no target",1.86,1.71,2.01,"✕ 1.86 ± 0.15"'); R(t,'["Early pulses, ³He",2.83,2.61,3.05,"✕ 2.83 ± 0.22"','["Early pulses, ³He",2.62,2.48,2.76,"✕ 2.62 ± 0.14"')
R(t,'["No target",274,25,29,46],["B₄C disc",400,15,25,60],["³He capsule",1211,14,15,71]','["No target",274,25,32,43],["B₄C disc",400,15,29,56],["³He capsule",1211,14,18,68]')
R('overview_2026-12-27/export_30dec.py','since 31 December: holistic10/refroom10/hard_time.csv, ROOM1231','since 31 December: holistic10/gamma10/hard_time.csv, ROOM1231 with measured capture photons'); R('overview_2026-12-27/export_30dec.py',"W + 'holistic10/refroom10/hard_time.csv'","W + 'holistic10/gamma10/hard_time.csv'")
print('bad',bad)
if not bad and 'dry' not in sys.argv: [open(B+f,'w',encoding='utf-8').write(s) for f,s in D.items()]; print('written',len(D))
