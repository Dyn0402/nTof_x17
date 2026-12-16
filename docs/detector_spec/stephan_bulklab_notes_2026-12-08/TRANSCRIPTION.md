# Stephan's bulk-lab notebook, June 2026: transcription

Source: email "Mx17 bulk lab" from Stephan Aune to Dylan, 2026-12-15 (no text, seven photos taken 2026-12-08). The
photos are not in git (public repo). They are on EOS,
`/eos/experiment/ntof/data/x17/detector_spec/stephan_bulklab_notes_2026-12-08/`, and in `photos/` on the desktop (EXIF
and GPS removed). They show pages 77 to 83 of the Saclay bulk-laboratory notebook,
10 to 24 June 2026: the resistance tests of the boards, the HV tests after the bulk, and the batch of three boards of
17 June. Transcribed by Claude on 2026-12-16 and not yet checked by Stephan.

Conventions: the left column is the notebook in its own French, as written (abbreviations kept); the right column is
the English. `[?]` marks a reading I am unsure of. Dates are day/month. Currents are in µA unless the page says nA.
"↘" means the current was falling when it was read, "→" stable, "↗" rising.

## Page 77 (photo …524208): 10 June 2026, resistance test

| notebook | English |
|---|---|
| 10/06/26 Test résist MX17 | Resistance test, MX17 |
| PCB 4 : 2,5 ± 0,5 Mohm sur 9 pts ; contact HT ok | PCB 4: 2.5 ± 0.5 MΩ over 9 points; HV contact OK |
| PCB 1 : 4,5 ± 0,5 Mohm sur 9 pts ; contact HT ok | PCB 1: 4.5 ± 0.5 MΩ over 9 points; HV contact OK |
| Micro → largeur piste 466 µm [?, could be 486] | Microscope: strip width 466 µm [?] |
| Ponçage + CIF + brosse + papier 4000 (2 sens léger) + four 50 °C 20 min | Sanding + CIF [a cleaning product?] + brush + 4000 paper (both directions, lightly) + oven 50 °C 20 min |
| PCB 4 : mesure Mohm : 3,15 3,7 3,9 / 3,5 3,1 3,2 / 2,8 1,8 2,5 ; contact ok | PCB 4 after sanding, MΩ on a 3 × 3 grid (mean 3.07, rms 0.65); contact OK |
| Mesure sur feuille étalon Suragus 10,16 kΩ ; mesure 13, kΩ ± 0,2 | Check on a Suragus reference sheet of 10.16 kΩ: reads 13.[?] ± 0.2 kΩ |
| Mise en bulk. Pb → pas assez de cale sous PCB → mesh plein de plots après 1er dév 1,8 (déjà à 0,3 qq un) → débulk !! | Bulk. Problem: not enough shim under the PCB → after the first development (1.8 [min?]) the mesh is full of pillars [loose pillars on the mesh?] (some already at 0.3) → de-bulked! |

## Page 78 (photo …527144): 15 and 16 June

| notebook | English |
|---|---|
| 15/06 MX17 mesure et ponçage : PCB 6 → 3 MΩ ± 0,5 ; PCB 2 → 4 MΩ | Measurement and sanding: PCB 6 3 ± 0.5 MΩ; PCB 2 4 MΩ |
| Mesure bulk vendredi D2 : Pb inso → plot + gros | Bulk of Friday (12 June), D2: exposure problem → larger pillars (= chamber B, det2; "giant pillars") |
| Test HT : 100 V 40 nA ; 200 120 ↘ ; 400 240 ↘ ; 600 400 ↘ ; 800 500 ↘ ; 900 700 ↘ ; 1000 2000 ↘ ; +1 mn 1000 1700 ↘ ; +1 mn 1000 1650 → ; 10h04 1000 1680 ; 10h10 1000 1650 ; 800 100 nA | HV test of D2, current in nA |
| → lavage eau froide + déio + four 50 °C : 1000 V 3,1 nA ↘ ; 800 V 0,16 → intégré | after washing (cold water, de-ionized water, oven 50 °C): 3.1 nA at 1000 V, 0.16 nA at 800 V → integrated into a chamber |
| 16/06 D3 mesh à ~11 N/cm : 200 V 60 nA ↘ ; 400 110 ↘ ; 600 300 ; 800 500 ; 1000 1100 ; +1 mn 1000 600 ; +2 mn 550 | D3 (= chamber A, det3), mesh tension ~11 N/cm, HV test in nA |

## Page 79 (photo …529043): D4, and the batch of 17 June

| notebook | English |
|---|---|
| D4 mesh à 15 N/cm → pli sur côté : 200 V 125 nA ↘ ; 400 V 460 ; 600 V 2800–3000 nA ; 800 V 21 µA ; 9h25 800 V 21 µA ! | D4, mesh at 15 N/cm, a fold on one side; 21 µA at 800 V |
| 17/06 [?, written "13/06"] Fab MX, 3 PCB : A propre et trous kapton dessous / haut droite ; B résidu colle dessous ; C résidu colle dessous, scratch kapton dessous | Production, three PCBs: A clean, holes in the Kapton underneath / top right; B glue residue underneath; C glue residue underneath, scratched Kapton underneath |
| Laminage : A petite bulle × 1 ; B pli ; C pli | Lamination: A one small bubble; B a fold; C a fold |
| Insolation : A 2 × 5 mn (6 + 4) ; B 2 × 5 ; C 1 × 5 + 1 × 10 mn | UV exposure times |
| Mesh : A normal M3 11 N/cm ; B normal M3 11 N/cm ; C old M3 9 N/cm | Mesh: A and B the normal "M3" mesh at 11 N/cm; C an old "M3" mesh at 9 N/cm |
| Dév : A ~ok ; B plein de plots out ~3 × qq cm² + mesh écaillée [?] ; C qq plots out. Oven (A, B) / sur plaque (C) | Development: A about OK; B many pillars out over ~3 × a few cm², mesh flaking [?]; C a few pillars out. Cured in the oven (A, B) or on the hot plate (C) [?] |

## Page 80 (photo …533437): 22 and 23 June, HV tests of A, B, C

| notebook | English |
|---|---|
| 22/06 Test HT, A (HT sur mesh !) : 100 25 nA ! ; 200 4,8 µA ; 400 10 µA ; 600 15 → rien avec caméra thermique | A with the HV on the mesh (by mistake?): µA currents, nothing seen with the thermal camera |
| → lavage, soufflage ET HT sur anode : 100 0,2 ; 200 0,4 ; 400 0,85 ; 600 1,24 ; 800 1,9 ; 1000 20 | washed, blown dry, HV on the anode (resistive strips): µA |
| → lavage eau chaude + déio + 50 °C | washed with hot water + de-ionized water, 50 °C |
| B : manque des plots sur 2 zones du dessus → ~1 cm², ~2,5 cm² : 100 0,3 ; 200 0,6 ; 400 1,3 [?] ; 600 2,8 ; 800 5,6 ; 1000 46 → lavage | B: pillars missing in two areas (~1 and ~2.5 cm²) |
| C : manque des plots sur ~7 zones ! 100 0,09 µA ; 200 0,16 ; 400 0,32 ; 600 0,5 [?] ; 800 0,6 ; 1000 0,72 ; 1000 0,370 µA 15h21 | C: pillars missing in ~7 areas |
| 23/06 C : 1000 2 µA ; 800 1,3 ; 600 0,9. T = 18,5 [°C], h = 98 % ! | C next day at 98 % humidity |

## Page 81 (photo …534900): A, B, C after 50 °C

| notebook | English |
|---|---|
| A (50 °C) : 100 0,09 ; 200 0,16 ; 400 0,5 → 0,3 ; 600 0,8 ; 800 1 ; 1000 23 ; 800 7 ; 600 62 [?] ; "test à 1200 → 140 nA image" [?] | A after 50 °C, µA |
| B (50 °C) : 200 0,7 ; 400 1,2 ; 600 2,4 ; 800 6 | |
| C : 200 0,4 ; 400 0,8 ; 600 1,2 ; 800 1,8 ↘ ; +5 mn 1,6 ; +20 min 1,6 | |
| A sorti du four 50 °C : 800 7 µA ↗ | A out of the oven |
| B sorti du four 50 °C : 800 6,6 ↘ ; +1 mn 5,4 ; +10 6 | |
| C collage sur rohacell : 800 2,3 ↘ | C after gluing on the Rohacell |
| B 800 1,7 [?] ↘ ; A 100 6,9 µA ! 800 63 µA ! ; C 100 2 ↘ +20 min 1,3 | |

## Page 82 (photo …542719, rotated): bulk D on PCB 3, 24 June

| notebook | English |
|---|---|
| Bulk D, PCB n° 3 → laminage sans support : lam ok ; inso 10 + 5 ; dév 0,3 + 0,6 + 2 × 1,8 ok → perte de qq plots ; four | Bulk D on PCB 3 (= chamber C, det6), laminated without support; a few pillars lost in development |
| Test HT A : 100 3 ; Test HT B : 100 1,3 ; 200 2,8 → lavage + 50 °C | |
| sorti four qq pli → [sketch of a board with a band of marks on one side] | out of the oven, a few folds |
| 24/06 Test HT, T = 19 °C, H = 83 %. A : 200 0,2 ↘ ; 400 0,4 ↘ ; 600 0,7 ↘ ; 7h37 800 1 ↘ ; 7h38 0,5 ; 1000 14 ; 7h39 800 2,9 ; 900 7,4 ; 800 5 ; 400 3 [?] | |
| montage avec méca : 800 12 µA, 10 | A mounted in its mechanics |
| mise en Ar à 40 l/h : 0 min 10 ; 4 min 8,5 → pas d'argon ! | flushed with argon at 40 l/h: no argon (flow)! |
| mise en Ar direct : 400 0,4 ↘ ; 400 0,3 ↘ ; 400 0,4 | |

## Page 83 (photo …544634, rotated): A, B, D in argon, D in air

| notebook | English |
|---|---|
| A : 400 6 µA ! ; 100 0,01 ; 200 0,08 ; 300 0,11 ; 400 10 ; 350 0,1 ; 360 0,1 ; 370 0,3 → 0,4 ; 8h28 370 0,8 ; 360 0,08 ; 8h25 [?] 360 1,9 ; 350 0,09 | A in argon: discharges start near 360–370 V |
| montage B, 8h29 [?] : 300 1 ; 350 1,1 ; 400 1,1 ; 600 1,9 ↘ ; 800 5 ; 300 0,7 → mise en Ar : 300 0,5 (+30 s) ; 0,44 (+1 mn) ; 300 0,36 (+3 mn) ; 0,3 (+15) ; 350 5 ; 340 2,6 ; 330 1,3 ; 330 1,3 | B mounted, then in argon |
| 18,9 °C / 82 % H | |
| det D à l'air : 100 0,07 ; 200 0,14 ; 400 0,2 ; 600 0,4 ↘ ; 800 0,6 ; 900 4 ; 800 0,35 → 0,75 ; 800 0,38 ; 800 0,46 | D in air |
| D in Ar : 300 V 0,2 ; 330 0,17 ; 0,04 | D in argon |

## What this gives us

**Sheet resistance.** Four boards were measured before the bulk with a surface-resistance probe on nine points each,
all read as MΩ/□ (to confirm). **Before sanding** (10 June): PCB 4 2.5 ± 0.5, PCB 1 4.5 ± 0.5. **After sanding**: PCB 4
3.1 (1.8 to 3.9 over nine points, 10 June), PCB 6 3 ± 0.5 and PCB 2 4 (15 June, "mesure et ponçage"; taken as after
sanding, Dylan 2026-12-16). Sanding removes a little paste, so it raises the sheet resistance (PCB 4: 2.5 → 3.1). All
boards were sanded before they were integrated into a chamber (Dylan, 2026-12-16). On a Suragus reference sheet of 10.16 kΩ/□ the probe read
13 kΩ/□, about 28 % high, so the values corrected by that factor are 2.0 to 3.5 MΩ/□. Stephan quoted "about
3 MΩ/□, ± 40–50 %" at the meeting of 2026-12-15.

**Comparison with the data.** The charge spread along the strips gives 1.1–2.0 MΩ/□ (central production insulator,
W1 kernels; bracket over the insulator 1.0–2.2; W2 kernels about 7 % higher). Re-solved on 2026-12-16 for the
measured strip geometry (486 µm on 780 µm, gaps over the pad centres; `strip_geom_spread.py` here, results in
`strip_geom_spread_2026-12-16.jsonl`): 203.5 ns to spread one pitch at 1 MΩ/□ against 201.4 ns for the 550/800 strips, so the band
moves by 1 % (1.13–2.01). **Nothing downstream needs to be rerun for the sheet resistance.** The probe reads higher than
the data by a factor of 1.5 to 2, which is inside its ± 50 %. If the probe reads the strip pattern as a uniform sheet,
it measures ρ_s / 0.62 (the coverage), and the film value is 1.2–2.2 MΩ/□, in agreement. This depends on the probe,
which we do not know. The older shape fits of the Y wings (MX17_Geant FRESH_LOOK §20.2) wanted 3.1–4.3 MΩ/□ in
production-insulator terms, close to the raw probe values.

**The probe, and the paste values (2026-12-16, after Stephan's three photos; `probe_geometry.py` and `.json` here).** The
probe is two parallel bars of conductive fabric on foam, read by an ohmmeter through two wires. Stephan gives a 20 mm
opening and 40 mm long bars. Scaled on the ruler in the photos, the opening is about 18 mm and the bars are about 40 mm long
and 8 mm wide. This replaces the sentence above that says we do not know the probe.

- **The coverage correction applies.** The strips are isolated from each other, so the current flows only along them and
  the bars must lie across them. About 51 strips then conduct in parallel, and the probe reads the paste value divided by
  the coverage (486/780 = 0.623). The paste value is therefore the uniform-sheet value times 0.623.
- **Open: is the notebook number already per square?** On a uniform sheet the probe covers 20/40 = 0.5 square, so the
  ohmmeter shows half the sheet resistance. The notebook writes "Mohm", without a square.

| board, after sanding | notebook | A: already per square, x 0.623 | A with the reference sheet, x 0.78 | B: raw ohms, x 2 x 0.623 |
|---|---|---|---|---|
| PCB 4 | 3.07 | 1.91 | 1.49 | 3.83 |
| PCB 6 | 3.0 | 1.87 | 1.46 | 3.74 |
| PCB 2 | 4.0 | 2.49 | 1.95 | 4.98 |
| mean | 3.36 | **2.09** | 1.63 | 4.18 |

- With an 18 mm opening instead of 20 mm, case B is 11 % higher. Case A is 11 % higher too if Stephan multiplied by 2.
- **Case A is more likely, but this is an inference.** The reference sheet of 10.16 kOhm/sq can give at most 5.2 kOhm on the meter
  (3.0 to 3.8 if the sheet is wider than the probe), and the notebook says 13. Case B therefore needs 8 to 10 kOhm of contact resistance, more
  than the sheet itself. Case A needs 1.3 to 3.6 kOhm. Stephan also quoted "about 3 MOhm/sq".
- **The reference-sheet factor is doubtful.** If the excess is a contact resistance of a few kOhm, it is negligible
  at MOhm and should not be applied. We keep it as the low side only.
- Against the charge spread (1.13-2.01, bracket 1.0-2.2): case A agrees, case B is about 2.7 times higher. Case B would instead agree with
  the Y-wing shape fits (3.1-4.3 in production-insulator terms). The answer therefore decides between our two estimates.

**Board to chamber.** Dylan (2026-12-16): there is no way of knowing which PCB number became which chamber, so we
drop this. What the pages do say: D2 (bulked Friday 12 June, larger pillars) is chamber B (det2), and D3 (16 June) is chamber A
(det3), as in the dossier. Bulk D on PCB 3 (24 June) is chamber C (det6). The batch of 17 June (A, B, C) holds chambers
D and E; the dossier has board "B" → D (det7) and board "C" → E (det4). Which PCB number (1, 2, 4, 6) went into which
bulk is not written on these pages.

**Things that disagree with the paper or the dossier, for Stephan.**
- Mesh tension: 11 N/cm (D3, batch A and B), 9 N/cm with an "old" mesh (batch C, chamber E?), 15 N/cm (D4). Dylan
  (2026-12-16): the final tension was around 12 N/cm; the papers now say "about 12 N/cm" and the report gives the
  notebook's 9 to 15 N/cm.
- Strip width "466 µm" [?] on 10 June, against 486 ± 5 µm from the microscope photos.
- The HV test currents are well above the 1 µA aim at 800–1000 V for several boards just after the bulk, and fall after
  washing and drying. Humidity matters (98 % on 23 June).
