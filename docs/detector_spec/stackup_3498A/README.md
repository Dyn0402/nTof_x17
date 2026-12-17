# Readout board 3498-A stack-up

The readout board (CERN MPT workshop, offer 3498-A, 2025-03-27) was laid out by Bertrand Mehl. Stephan forwarded the
stack-up spreadsheet on 2026-11-24. We sent Bertrand our reading of it on 2026-11-24, and **Bertrand answered on
2026-12-14 with the production stack-up**. The production stack-up is now the reference for the board.

## Files

- `stack-up_3498-A_original.xlsx`: the spreadsheet as Stephan sent it (the design stack-up).
- `MX17_readout_3498A_stackup_annotated.xlsx`: our reading of it, as sent to Bertrand. Built by `make_annotated.py`
  (`PYLIB=<dir with openpyxl> python3 make_annotated.py <original.xlsx> <out.xlsx>`).
- `email_bertrand_2026-11-24.txt`: the short email sent to Bertrand (cc Stephan, Pierfrancesco) with the annotated
  sheet and the Gerber zip (`MX17_Geant/design/gerbers/readout_pcb`).
- `followup_questions_draft.txt`: the long first draft of that email. Most of its questions are now answered (see
  "What is still open" below).
- `email_bertrand_2026-12-16.txt`: our thanks, and the request for a price and lead time for 16 M1 cards and 4 readout
  boards (summary, without the prices).
- `bertrand_reply_2026-12-14/`: everything Bertrand sent.
  - `email_bertrand_reply_2026-12-14.txt`: the text of his reply.
  - `production_stackup_3498A.png`: the stack-up used for the production (the inline image of the email, `image001.png`).
  - `Copie_de_MX17_readout_3498A_stackup_annotated.xlsx`: our annotated sheet with his answers in column G.

## The production stack-up (Bertrand, 2026-12-14)

The table lists the board from the mesh side down. The production sheet names the copper layers ltop, L2 to L5 and
Bot. The Gerber attributes name the same layers L3 to L8, and we keep the Gerber names everywhere else. "9 → 30" means
a 9 µm copper foil plated up to 30 µm.

| layer (Gerber) | production name | what it is | material | thickness (µm) | copper area on the production sheet (dm²) |
|---|---|---|---|---|---|
| finish | Finition NiAu | on the top copper only | Ni about 5 µm, Au about 0.1 µm | (5) | |
| L3 | ltop | top copper: connector pads and the contacts of the resistive strips. No copper inside the active area | Cu, 9 → 30 | 30 | 10.52 |
| | | polyimide | UBE Upisel polyimide | 25 | |
| | | prepreg, 1 × 28 | EM-528 | 28 | |
| L4 | L2 | pads | Cu foil, 9 → 30 ("± a few µm") | 30 | 21.97 |
| | | prepreg, 2 × 50 | EM-370 | 100 | |
| L5 | L3 | Y strips | Cu, 17 base ("can be less than 17 µm with the preparation for the gluing") | 17 | 17.57 |
| | | core ("EPOXY" on the sheet) | EM-370 | 100 | |
| L6 | L4 | X strips | Cu, 17 base (same remark) | 17 | 17.57 |
| | | prepreg, 2 × 50 | EM-370 | 100 | |
| L7 | L5 | lands of the pad vias ("only for the vias") | Cu foil, 9 → 30 | 30 | 18.47 |
| | | prepreg, 1 × 28 | EM-528 | 28 | |
| | | polyimide | UBE Upisel polyimide | 25 | |
| L8 | Bot | no copper: "the copper is removed during the production" | | 0 | 0 |
| **total** | | | | **530** | |

The sum of the layers is 530 µm, which is exactly the total of the offer. The nickel and gold are not in this sum.
Inside the active area the top copper is absent, so the board is 500 µm thick there.

His other answers, from column G of the annotated sheet:

- Top copper "9 µm foil + 17 µm plating?": "Yes". The production sheet gives 9 → 30 µm, which is the number we use.
- "Polyimide (UBE Upilex?)": "Yes". The production sheet calls it UBE UPISEL. Upisel is UBE's copper-clad Upilex
  laminate without adhesive.
- "Is 25 + 25 = 50 µm the final thickness over the pads after pressing?": "The thickness is 28 µm of prepreg EM-528 +
  the 25 µm of polyimide." He does not say whether 28 µm is before or after the resin flows into the gaps between the
  pads.
- The three 100 µm dielectrics are all EM-370. The two thin prepregs are EM-528.
- L7 "GND": "Only for the vias". Our reading of the Gerber was right.
- Vias: "not filled but blind". He wrote this on the row of the L3 to L4 vias, which was the only row that carried the
  question. **The pad vias (L4 to L7) are not filled either** (Dylan, 2026-12-17: "We have already established that pad
  vias are NOT filled"). They are open, plated barrels.
- Board thickness 0.53 mm against 1.70 mm in our CAD: "May the 1,7 is the MUX board ?" So Bertrand knows of nothing
  that would make the readout board 1.70 mm thick.

He did not answer whether the Gerber files of 2025-05-23 are the production revision. The copper areas printed on the
production sheet give an indirect check (next section).

## Comparison with what we assumed

| quantity | assumed before | production | consequence |
|---|---|---|---|
| board thickness | 1.70 mm in the CAD and in Geant4 (5 × 264 µm of FR4 as a residual). 528 µm in Paper I, from the design sheet | **530 µm** (500 µm in the active area) | Geant4 had about 1.0 mm too much glass-epoxy behind the gas (1349 µm against 356 µm). Paper I changes by 2 µm |
| insulator between resistive strips and pads | response model: 50 µm Kapton + 25 µm acrylic glue, 70.5 µm effective. Paper I: 25 + 25 = 50 µm | **25 µm UBE Upisel + 28 µm EM-528 prepreg = 53 µm** nominal | the insulator is thinner than the response model assumed, by about 20 to 40 % (below) |
| pad copper (L4) | 34 µm (17 + 17) in Paper I, 26 µm in Geant4 and the response model | **30 µm** (9 → 30) | |
| top copper (L3) and via lands (L7) | 26 µm and 34 µm in Paper I, 26 µm in Geant4 | **30 µm** each | |
| strip copper (L5, L6) | 17 µm in Paper I, 26 µm in Geant4 | **17 µm**, possibly a little less | Geant4 had 9 µm too much on each strip layer |
| dielectric between Y and X strips | prepreg | a 100 µm EM-370 **core** with 17 µm copper on both faces | same thickness and material class |
| materials | "UBE polyimide", "EMC prepreg", unnamed prepreg | UBE Upisel polyimide; EM-528 for the 28 µm prepregs; EM-370 for the three 100 µm layers | all glass-epoxy except the polyimide, as assumed |
| L7 | via lands only (from the Gerber), "GND" on the design sheet | via lands only | confirmed |
| Ni/Au | unknown | about 5 µm Ni, 0.1 µm Au | on the top copper only, so outside the active area |
| vias | fill unknown | not filled | the barrels are hollow copper tubes (see "not modelled") |
| total copper | 128 µm from the design sheet, "about 68 µm" in the offer | 124 µm plated (30 + 30 + 17 + 17 + 30). The foils before plating add up to 61 µm, or 70 µm with the bottom foil that is removed | the 68 µm of the offer is probably the copper before plating. We could not reproduce it exactly |

### Are our Gerber files the production revision?

Bertrand did not say. The production sheet prints the copper area of each layer, and we can compare it with the area
in our Gerber files. The Gerber area is the board-average coverage from `MX17_Geant/scripts/gerber/analyze_cu_coverage.py`
times the 470 × 470 mm board face (22.09 dm²).

| layer | Gerber coverage | Gerber area (dm²) | production sheet (dm²) | difference (dm²) |
|---|---|---|---|---|
| L3 top copper | 0.0941 | 2.08 | 10.52 | 8.44 |
| L4 pads | 0.5645 | 12.47 | 21.97 | 9.50 |
| L5 Y strips | 0.3635 | 8.03 | 17.57 | 9.54 |
| L6 X strips | 0.3630 | 8.02 | 17.57 | 9.55 |
| L7 via lands | 0.3978 | 8.79 | 18.47 | 9.68 |

The production areas are larger than the Gerber areas by an almost constant 9.5 to 9.7 dm² on the four inner layers.
Our reading is that the production panel is larger than the board and carries copper outside the board outline (a
border), which the production sheet counts and our Gerber files do not. This reading is not confirmed. With it, the
four inner layers agree with our Gerber files to better than 0.2 dm², and the difference between the pad layer and
the strip layers is 4.40 dm² on the sheet against 4.44 dm² in the Gerbers. Therefore the inner layers of our Gerber
set are consistent with what was produced. The top copper differs by 8.4 dm² instead of 9.5 dm², so the top layer of
the panel either has a different border or differs from our file by about 1 dm². We cannot tell which.

### The insulator between the resistive strips and the pads

The resistive strips are printed on the polyimide of the board. Under the polyimide is the 28 µm prepreg, then the
pads. The response model (`MX17_Geant/response/common/constants.py`) assumed a 50 µm Kapton coverlay with 25 µm of
acrylic glue, which gave an effective thickness of 70.5 µm (expressed as Kapton of relative permittivity 3.5). With
the production stack-up the effective thickness is between 44 µm and 58 µm. The range covers two things we do not
know. The first is whether the 28 µm is the thickness before or after the resin flows into the 100 µm gaps between
the 30 µm thick pads (28 µm or 20.8 µm over the pads). The second is the permittivity of the two materials (3.2 to
3.5 for the polyimide, 3.2 to 3.8 for a prepreg this rich in resin). The pad vias are not filled, so they could take
more resin and thin the layer further. The glass cloth of the prepreg sets a floor near 40 µm.

| stack over the pads | effective thickness (µm) | capacitance per area, relative to the model | prompt sum rule S(0)/C(0) |
|---|---|---|---|
| response model as shipped (50 µm Kapton + 18.8 µm glue) | 70.5 | 1 | 0.882 |
| production, 28 µm of prepreg over the pads | 51 to 58 | 1.19 to 1.34 | 0.901 to 0.912 |
| production, resin fills the pad gaps (20.8 µm over the pads) | 44 to 50 | 1.36 to 1.53 | 0.913 to 0.922 |

We solved the response kernels for the production insulator on 2026-12-14
(`MX17_Geant/design/report/PRODUCTION_INSULATOR_2026-12-14.md`). Three things follow for the response model.

1. The capacitance of the resistive layer per unit area is 1.29 times larger (1.19 to 1.53 over the bracket).
2. The prompt signal induced on the pads hardly changes. The captured fraction goes from 0.853 to 0.860, which is
   +0.8 % (−0.3 to +2.6 % over the bracket). The sum rule alone suggested 2 to 5 %. The thinner insulator does give
   +3 %, but the first copper layer under the pads (L5) is 100 µm below them and not 264 µm, and it takes most of
   that back. The model treats L5 as a grounded plane, while it is the Y-strip layer, so this number is uncertain at
   the level of 1 to 2 %.
3. The sheet resistance that we inferred from the charge spread was 1.4 to 2.6 MΩ/□ with the smaller capacitance.
   Redone with the kernels of the production insulator it is 1.1 to 2.0 MΩ/□ (1.0 to 2.2 over the bracket).
   *(2026-12-16: this band is retired. No sheet-resistance value is decided; see `../DECISIONS_LEDGER_2026-12-17.md`
   §2. Stephan gives about 3 MΩ/□, ± 40–50 %; our derivations give 4.0 ± 0.7 from the probe and 3.6 ± 0.7 from the
   charge spread.)*

The reconstruction (`wft/`) does not use the insulator thickness, since its spreading kernel is calibrated on data.
The shipped kernels stay the default of the solver. The production stack is selectable by name, and kernels of its
central case are on EOS (`response_sim/s1_w2_prod3498A_nx1560/`). We do not switch the default before we know which
corner of the production bracket is real.

The material data come from the manufacturers' data sheets found online, not from Bertrand: EM-370(D) has a relative
permittivity of 4.1 at 1 GHz, EM-528 has 3.5 to 3.8 depending on the resin content, and Upisel-N (on Upilex-VT) has
3.2. Bertrand wrote "EM-370" without the suffix of the grade.

### Not modelled in the first audit (the pad vias are modelled since 2026-12-17)

- The pad vias. Each of the 262 144 pads has a plated hole of 0.25 mm diameter from L4 to L7, 334 µm deep. The pad
  vias are not filled (Dylan, 2026-12-17), so each is an open copper tube. If the plating in the hole is 20 µm thick
  (our assumption; the plating thickness is the only unknown), the barrels hold as much copper as a full sheet of about
  9 µm. That is about 0.06 % of a radiation length, behind the gas. The material table of Paper I carries it as a row
  since 2026-12-14. The Geant4 header places the barrels and their empty bores since MX17_Geant `dcb8e88`
  (2026-12-17); the bores remove about as much material as the barrels add, so the net x/X0 is about zero.
- The Ni/Au finish. It is on the top copper only, which is outside the active area.

## What is still open

Items 2 to 5 were left out of the email of 2026-12-16 on purpose (Dylan: is it critical?). The reconstruction uses none
of them, and item 2 moves the simulated prompt signal by 1 to 2 % only. We quote the range instead.

1. ~~The 1.70 mm of the mechanical CAD~~ **Settled by Dylan, 2026-12-17:** nothing fills the slot; only the 5 mm
   Rohacell is glued directly under the board. The CAD's space between the Rohacell top and the frame bottom is
   1.600 mm, a generic board thickness, and the screws close the stack by 1.17 mm, so the drift gap and the
   window-to-mesh distance do not change. Geant4 puts the 0.53 mm board directly on the Rohacell.
2. Whether 28 µm is the thickness of the top prepreg before or after pressing (the question above).
3. ~~Whether the pad vias are open~~ **Settled by Dylan, 2026-12-17: not filled.** Only the barrel plating thickness
   is unknown (20 µm assumed).
4. Whether the Gerber files of 2025-05-23 are the production revision (the inner layers are consistent with it).
5. The grade of EM-370 and the glass style of the prepregs. These matter only for the permittivity and the radiation
   length at the level of a few percent.

## Where the production stack-up is used (updated 2026-12-14)

- `docs/detector_spec/spec.py` (the specification page) and `CONSTRUCTION_DOSSIER.md` §3 and §5.
- Paper I: `papers/paper1_v2/figs/make_material_stack.py` (figure and material table), the board table in
  `papers/paper1_v2/sections/A0_construction.tex` and `papers/paper1_techreport/sections/T2_design_production.tex`,
  and the sentences on the board in the design sections of v2 to v5.
- Geant4: `MX17_Geant/shared/MX17ModuleGeometry.hh` (`AsBuiltSpec`, MX17_Geant commit `e932346`). The old 1.70 mm
  board is still available as `mm_sim --cad-board`. `MX17_Geant/design/NEEDED_INPUTS.md` §6 has the model table.
- Response model: `MX17_Geant/response/common/constants.py` has the production insulator as a named stack next to the
  shipped one, and `MX17_Geant/design/report/PRODUCTION_INSULATOR_2026-12-14.md` compares the two. The shipped kernels
  are unchanged and stay the default.
- Board bow: `MX17_Geant/mechanics/pcb_bow/REPORT.md` is rewritten for the 0.50 mm board.
- Geant4 comparison of the old and new boards: `MX17_Geant/reports/board_2026-12-14/REPORT.md`.
- Questions for Stephan and Bertrand that came out of this work: `QUESTIONS_STEPHAN_2026-12-15.md` in this folder.

## What the thinner board changes in the simulation

We compared the two boards in Geant4 with 8 MeV electrons at normal incidence (100 000 events each, `mm_sim -m full`).
The mean energy deposited in the drift gas is the same, 8.14 ± 0.03 keV with both boards. Therefore the chamber signal
in the simulation does not depend on the board model. The mean energy deposited in the board decreases from 626 keV
to 268 keV. The mean energy deposited in the SiPM wall and the liquid scintillator behind the chamber increases from
4917 keV to 5187 keV, about 5 %. This means that simulated electron energies in the scintillators made with the old
board are about 5 % too low at 8 MeV.

The board-bow study assumed a 1.6 mm board. It was reworked on 2026-12-14 for the 0.50 mm board
(`MX17_Geant/mechanics/pcb_bow/REPORT.md`). For the nominal mounting the gas overpressure gives a dish of 1.11 mm at
3 mbar and 1.38 mm at 5 mbar, against 0.25 to 0.44 mm for the 1.6 mm board. Over the range of mountings that we
consider, 3 mbar gives 0.48 to 1.61 mm. The measured dish is 1.2 to 2.3 mm. Therefore the gas overpressure can explain a
large part of the dish, or all of it, and the earlier statement that it explains a third at most does not hold. The
answer depends on the overpressure, which was not recorded, and on how firmly the board edge is held in its plane.

## Analyses that still carry the old board

These analyses were made with the old numbers. They are not redone here. Each line says which old number the analysis
uses, so that we know what to check when one of them is used again.

- Redone 2026-12-14: the capacitances between the pads and the strips
  (`papers/paper2/hits_daq/research_notes/Capacitive coupling in strip microTPCs/mechanism_and_scaling.md`). The new
  solve and its report are in `capacitance/REPORT.md` in this folder. The capacitances grow by about 10 %, not by the
  factor 2.5 that the layer spacing suggests, because each pad's buried copper sits under that same pad.
- Redone 2026-12-14: the γ-flash charge accounting (`ntof_processing/mm_flash/production_insulator_table.md`).
- Redone 2026-12-14: the board bow (`MX17_Geant/mechanics/pcb_bow/REPORT.md`; the model text of
  `rerun/model_audit/followups/fb_bow_maps/physmodel.py` and `make_bow_deck.py` is corrected). The tracked HTML of the
  bow-maps deck is not regenerated, because some bench inputs are not on this machine.
- The MPGD slides draw the board at 1.70 mm (the constant in `mpgd26/scenes_chamber.py` is corrected, the slides are not rebuilt).
- Every Geant4 production made between 2026-08-06 and MX17_Geant commit `e932346` has the 1.70 mm board. The
  productions made before 2026-08-06 have the legacy module, a 554 µm board with 104 µm of solid copper. The n_TOF
  neutron campaign of 23 July is one of them, and `ntof_calorimetry/wall_plastic.py` reads it. A scan of the three
  boards (`MX17_Geant/reports/board_2026-12-14/REPORT.md`) estimates what changes. The chamber signal does not
  change. Behind the chamber an electron keeps 0.15 MeV more than with the legacy board and 0.36 MeV more than with
  the 1.70 mm board, and it scatters about 0.7 times as much. The data-to-Geant4 ratios of the plastic counters
  (1.02 to 1.05, C1 1.15) would fall by about 0.03, and those of the walls (0.95, 0.96) would rise to about 0.98
  to 1.01. These are estimates. No analysis was rerun.
- The energy estimators trained on the single-electron samples of October (`ntof_calorimetry/mm_edep_combo.py`,
  `g4_response.py`) are on the 1.70 mm board. Below 4 MeV they shift by 0.3 to 0.4 MeV with the production board.

