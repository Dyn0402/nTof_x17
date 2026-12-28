"""write_findings.py -- builds FINDINGS.txt and beam_description.md, S2 numbers filled from source/S2_full.parquet."""
import numpy as np,pandas as pd,glob,json
Q=pd.read_parquet('source/S2_full.parquet'); O=Q[~Q.inbeam]; nap=sum(json.load(open(f))['events'] for f in glob.glob('/tmp/beamsim_g4/runs/ap_*.json')); nfa=sum(json.load(open(f))['events'] for f in glob.glob('/tmp/beamsim_g4/runs/face_*.json')); rf=sum(len(np.fromfile(f[:-5]+'.rec','u1')) for f in glob.glob('/tmp/beamsim_g4/runs/face_*.json'))
def v(q):
    w=O.w[q]; s,e=w.sum(),np.sqrt((w**2).sum()); return f'{s:.1e} +- {e:.0e}'.replace('e+0','e') if s>0 else '0'
n=O.pdg==2112; g=O.pdg==22; late=O.t>1e6
S=dict(nap=nap,nfa=nfa,rf=rf,nhi=v(n&(O.E>=10)),nmid=v(n&(O.E>=.1)&(O.E<10)),nlow=v(n&(O.E<.1)),gam=v(g),glate=v(g&late),nlate=v(n&late))
F='''BEAMSIM - what beam arrives at our capsule, from n_TOF's own simulation and commissioning files               27 December 2026
All numbers are per pulse of 7e12 protons. "File" is the published flux file Final_evaluated_flux_Phase4_EAR2. "Station" is 19.5 m above the target.

ANSWER IN TEN LINES
 1  Do we have a full description of the beam? For neutrons inside the beam, yes: measured up to 200 MeV. For photons, charged particles and everything outside the beam we have simulation only.
 2  Between 5 and 200 MeV the file is a measurement by one fission chamber. The versions of that chamber that I could read give 0.93 to 1.05 times the 12B of the file. n_TOF's FLUKA gives 1.14, their Geant4 gives 1.31 to 1.48.
 3  Our repo has a mistake of a factor 2: one FLUKA run of the Phase-4 dump has 100,000 protons, not 50,000. All absolute numbers in ntof_gamma_flash/source_terms and hall_g4 are 2 times too high. Shapes are right.
 4  With this correction our transport of the dump agrees with n_TOF's own simulated flux to 1-6 % from 0.1 eV to 200 MeV. Before the correction it would have failed by a factor 2.
 5  The real collimator changes the predicted 12B by a factor 0.98 (+0.02, -0.05). Neutrons that scatter in it are < 0.3 % of the beam inside 22 mm. At 19.65 m (role flight) the beam is wider and the
    factor is 0.95 (+0.02, -0.05) in total. The profile and the halo cannot explain P1 (1.97).
 6  Outside the beam there are some 45 neutrons above 10 MeV per cm2 at 5-50 cm and 9 at 0.5-1.5 m, against ~2e5 in the wrap. This field gives 28 and 9 nSv; n_TOF measured 25 to 3.5 nSv.
 7  Charged particles from the target do not reach us, because the sweeping magnet removes them. A few hundred protons and electrons per pulse are made behind it and lie inside 22 mm. They make < 0.01 12B per pulse.
 8  Delayed photons are in the beam until ~5 ms: 7.8e4 (1-2 ms), 2.2e4 (2-3 ms), 1.0e4 (3-5 ms), 1.3e3 (5-12 ms). Scattered into the arms, 95 % of them are below 0.6 MeV and 0.5 % are above 1 MeV. They cannot be the early captures of P2.
 9  The strongest neutron source in the hall is the lead collimator in the lower pipe, if it was mounted: 1.2e6 neutrons of 0.1-10 MeV per pulse, against 2.1e5 without it. This does not depend on the target.
10  A source term for role room is in source/: S2_beam.npy with S2_outside.npy (at the floor), or S1_*.npy (below the second collimator). Format: BOARD.txt 14:23.

TABLE
what                                              | size +- error                                | status               | consequence                                 | script or source
protons per run of the Phase-4 FLUKA dump         | 100,000 (121 of 121 .out files read)         | read from n_TOF files| absolute numbers of our older notes x 0.5   | flux_compare.py; EOS data_fluka_4.5.1/*.out
our dump + optics / n_TOF's own simulated flux    | 0.94-1.06, 0.1 eV-200 MeV; 1.19 below 0.1 eV | simulated, test passed| the factor 2 is established                | flux_compare.py, flux_bands.csv
12B fold, 235U chamber alone / file               | 0.93 absolute, 1.05 tied to low energies     | measured             | 494 -> 460 to 519                           | flux_compare.py; 28APR23_ratios_flux_EAR2.root
12B fold, preliminary file of May 2023 / file     | 1.00 (all bands < 0.2 %)                     | measured             | no change                                   | flux_compare.py
12B fold, n_TOF FLUKA / file; our transport / file| 1.14; 1.12 (stat 0.4 %)                      | simulated            | 494 -> 563; 553                             | flux_compare.py
12B fold, n_TOF Geant4, 5 physics lists / file    | 1.31, 1.33, 1.41, 1.43, 1.48 (stat 1 %)      | simulated            | target simulations spread by 1.3; none 1.97 | models.py, models.csv
12B, real collimator / black collimator           | 0.984-1.001 with the PE plug; 0.95 bore only | simulated            | factor 0.98 +0.02 -0.05                     | ring2.py, ring2.csv; hall_g4 0.986
12B, other bores (steps, B4C end, 20.0 mm exit)   | 0.92-0.98 (before the plug)                  | simulated            | none above 1                                | ring.py, ring.csv
12B, collimators 2-14 mm off, source 3-10 mm off  | change < 1 %                                 | simulated            | negligible                                  | ring.py
12B, station at 19.35 / 19.60 / 19.95 m           | +2 / -3 / -9 % against 19.475 m              | simulated            | at 19.65 m x 0.966 (interpolated)           | ring.py, pose (10,4.5), bore only
fast beam centre against slow beam centre         | ~1.6 mm to D and ~2 mm to A                  | simulated, sides inferred | small shift of the fast beam           | ring.py, prof_g4.py
scattered neutrons inside 22 mm, > 13.6 MeV       | < 0.3 % of the beam                          | simulated            | no halo in the wrap                         | prof_g4.py, 1.5e6 events, 4 configurations
dose of the neutrons outside the beam             | 28 (5-50 cm), 9 (0.5-1.5 m) nSv              | simulated            | size of the halo right to a factor ~2-3     | dose.py; measured 25-3.5 (role beamdoc)
protons / electrons > 1 MeV inside 22 mm          | 270 +- 210 / 170 +- 70                       | simulated            | < 0.01 12B                                  | station.py, station_*.csv
pions, muons inside 22 mm                         | none in the sample, < ~100                   | simulated            | < 1 12B even if all negative ones stopped   | station.py
photons > 17.5 MeV inside 22 mm                   | 4.4e3                                        | simulated            | 13C(g,p)12B: ~0.01 per pulse                | beam_photons.py; 5 mb and 1 g/cm2 C assumed
delayed photons > 1 ms scattered to the arms      | ~1.1e4, of these 53 above 1 MeV              | simulated            | soft singles at 1-3 ms only                 | beam_photons.py; one Compton scatter, 2 g/cm2
neutrons > 10 MeV leaving the floor outside beam  | {nhi}                             | simulated            | in S2_outside.npy                           | make_s2.py, {nap} events
neutrons 0.1-10 MeV, same                         | {nmid}                             | simulated            | in S2_outside.npy                           | same
neutrons < 0.1 MeV, same                          | {nlow}                             | simulated            | far too few for the early field             | same
neutrons later than 1 ms, same                    | {nlate}                             | simulated            | the slow hall field is not from the floor   | same
photons, all / later than 1 ms, same              | {gam} / {glate}         | simulated            | in S2_outside.npy                           | same
leakage through the steel body of the collimator  | 7e3 n > 10 MeV, 6e3 n < 10 MeV (+-40 %)      | simulated            | 0.5 % of what comes from the bore: negligible | face_dec.py, 1.6e6 December events on the full face
neutrons from the lead in the lower pipe          | 1.2e6 (0.1-10 MeV), 2.1e5 without it         | simulated            | the lead must be in room's geometry         | station.py; volume Insert_lead@1850

FIGURES
fig_flux_versions.png   Flux versions divided by the file. The chamber (points) is flat within 10 % where 12B is made. FLUKA (line) is 26 % high at 13.6-20 MeV and 8-10 % high at 20-50 MeV.
fig_target_models.png   12B production for the simulations of the target. They differ from each other by 1.3. None reaches the factor that the drawn wrap needs.
fig_profile_fast.png    Neutrons above 13.6 MeV against radius. The points are neutrons that reacted in the collimator. At the wrap they are 500 times below the beam.
fig_beam_photons.png    Photons in the beam against time. They end at ~5 ms.
fig_energy_time.png     Time in target and moderator, and arrival time, for each energy decade.
fig_floor_source.png    What leaves the floor outside the beam, against time.

CORRECTIONS FOR THE REPO (the lead decides)
a  ntof_gamma_flash/source_terms/fluka_dump.py and hall_g4/make_source.py: protons per run 50,000 -> 100,000. FINDINGS.md there also says 559 runs; the folder holds 599. The "x 0.43 to match the measured beam" becomes ~x 0.86.
b  source_terms and gamma-flash README say that no charged particle leaves the target towards EAR2. The Phase-4 dump cannot show this, because its routine (mgdraw_beta.f) writes only neutrons and photons.
   The Phase-3 dump writes all particles. Without the magnet 1.4e4 p, 3e4 e-, 3e3 e+, 9e3 pi+ and 9e3 pi- would reach the collimator exit. With 0.2 T x 1.13 m none of 20,000 traced per species does (charged.py). The conclusion stays.

OPEN POINTS, and the test on existing material
1  Which lead was in the lower pipe during our run? A drawing exists, no photo. Test: the 5.19 eV silver peak of role flight, and a no-target run in room's Geant4 with and without the lead.
2  Why do the simulations of the target exceed the chamber by 8-26 % (FLUKA) and 31-48 % (Geant4)? Our data cannot decide this unless the carbon mass is known better.
3  To ask n_TOF: the histograms of the 238U foil and the 2022 evaluation; the normalisation of the full FLUKA of 2026 (its beam is ~1.5 times its own transport; protons per run could be the reason, this is a guess);
   the real steps and materials of the second collimator; which lead rings were in the pipe in July and August 2026.

NOT DONE
- The tables are for 19.5 m. Role flight measures 19.63-19.68 m. Arrival times grow by 1 %, and the profile effect is in line 5.
- No measured halo exists in the files I could read. One search of EOS stopped at its time limit, so the search is not complete.
- The dose coefficients were typed from memory (+-15 % assumed) and the positions of the dosimeters are not known to me. The agreement is a test of size only.
- The total cross sections in ring.py are values typed from memory. hall_g4 is the independent check, and it agrees to 1.5 %.
- Charged particles at the station were not simulated above 101 us, and the December runs hold sources above 1 keV only.
- The photon numbers of the dump have no measurement to compare with. FLUKA's neutrons are 8-35 % high, so the photons may be wrong by a similar amount.
- The source shifted by the proton beam was tested by moving our dump, not with n_TOF's data_beam_plus3mm files.
'''.format(**S)
open('FINDINGS.txt','w').write(F)
D='''# The beam at our station (19.5 m, EAR2, 21.8 mm capture collimator)

All numbers are particles per pulse of 7e12 protons. "Measured" means a detector of n_TOF. "Simulated" means n_TOF's FLUKA dump of the target, carried to us by straight lines or by Geant4.
The errors in the table are statistical. An entry "< 100" means that the simulated sample holds no particle.

- **Neutrons inside 22 mm** are the published file, corrected to 2026 with `ear2_beam/flux.py` (0.96 below 0.1 eV, 0.98 above). The file is measured up to 200 MeV. From 5 MeV upwards it rests on one fission chamber (quoted 5.3 % statistical per bin, 3.4 % systematic).
- **Neutrons outside**: above 1 keV at 19.5 m for r < 1.5 m, with the lead collimator in the lower pipe. Without that lead the entries between 1 keV and 1 MeV fall by about 10, and the entry 1–10 MeV falls by 3.5. Below 1 keV the entry counts what leaves the floor for r < 4.5 m.
- **Photons**: nobody has published a measurement that we know of. The numbers are FLUKA's, not corrected to the measured neutron flux.
- **Charged particles**: those from the target are removed by the sweeping magnet. The entries are made in the collimator, the plug, the windows and the air during the first 101 µs.
- **Not known**: any measured halo; charged particles by measurement; what comes back from the beam dump and the ceiling (role room).

'''+open('beam_table.md').read()+'''

## Photons in the beam by time (simulated, per pulse)

'''
T=pd.read_csv('beam_photons.csv',index_col=0).iloc[:,:-2]; D+='| energy | '+' | '.join(T.columns)+' |\n|'+'---|'*(len(T.columns)+1)+'\n'+'\n'.join('| '+i+' | '+' | '.join(f'{x:.1e}' if x else '0' for x in r)+' |' for i,r in T.iterrows())
E=pd.read_csv('etime.csv').iloc[:12]; D+='''

## Energy and time (simulated)

The delay is the time between the protons and the neutron leaving the target. The arrival is at 19.5 m after the gamma flash, and the flash comes 65 ns after the protons.

| energy (eV) | delay, 5 / 50 / 95 % (µs) | arrival, 5 / 50 / 95 % (µs) |
|---|---|---|
'''+'\n'.join(f"| {r.E_lo_eV:.0e}–{r.E_hi_eV:.0e} | {r.delay05_ns/1e3:.3g} / {r.delay50_ns/1e3:.3g} / {r.delay95_ns/1e3:.3g} | {r.tflash05_ns/1e3:.4g} / {r.tflash50_ns/1e3:.4g} / {r.tflash95_ns/1e3:.4g} |" for r in E.itertuples())+'''

Scripts: `describe.py`, `station.py`, `beam_photons.py`, `etime.py`, `make_s2.py`, `charged.py`. Tables: `beam_table.csv`, `station_*.csv`, `beam_photons.csv`, `etime.csv`.
'''
open('beam_description.md','w').write(D); print(S)
