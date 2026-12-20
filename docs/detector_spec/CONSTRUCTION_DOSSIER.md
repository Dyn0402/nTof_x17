# MX17 chambers: how they were designed and built (dossier for Paper I, Section 3)

Compiled 2026-11-25 for the Section 3 rewrite of Paper I v2; the readout-board rows were updated on 2026-12-14 with
Bertrand Mehl's production stack-up. **Audited on 2026-12-17 against `DECISIONS_LEDGER_2026-12-17.md`**, which is the
reference: where this file and the ledger disagree, the ledger wins. This file collects everything we could find about the
design and construction of the five chambers (A–E), says where each fact comes from, and marks where the sources
disagree. Section 3 of the paper (`papers/paper1_v2/sections/03_design.tex`) and its construction appendix
(`A0_construction.tex`) are condensed from it.

**This repository is public.** Prices, phone numbers and personal remarks from the sources are left out on purpose.

Status marks used below: **[S]** Stephan wrote or said it, **[D]** Dylan's account (Paper I v2 feedback note,
2026-11-25), **[G]** production Gerber files, **[Q]** CERN MPT offer 3498-A and its stack-up sheet, **[B]** Bertrand Mehl's
production stack-up and answers of 2026-12-14 (`stackup_3498A/bertrand_reply_2026-12-14/`), **[L]** our
logbooks and bench run configurations, **[M]** measured in our data, **[P]** measured on the Saclay microscope photos (`microscope_2026-12-15/FINDINGS.md`), **[?]** not confirmed, **[≠]** the sources
disagree.

## 0. Sources

| source | what it holds | where |
|---|---|---|
| Stephan, "Mx det.docx" (email 2026-11-24, "Detector Paper Draft") | his first notes for Section 3: design choices, the 2D-pixel pattern, why strips, pastes, bulk process, mesh, HV test | CERN mailbox; text copy outside the repo |
| Stephan, "MMX17 V1.4.2.pptx" (14/03/2025, sent by Thomas 2025-09-04) | the original design: specification, pixel pattern, stack options A/B, HV contact, multiplexing cards | CERN mailbox |
| Stephan, "MX17 Detector part for test report.docx" (2026-02-27) | outline: concept, readout PCB, multiplex card, bulk, mechanics, µTPC mode, field degrader | CERN mailbox |
| CERN MPT offer 3498-A (Rui De Oliveira, 2025-03-27) and the Stephan–Rui–Bertrand thread (Mar–Sep 2025) | board specification (6 layers, 530 µm, ~270 000 vias), multiplexing cards, the job split CERN/Saclay | CERN mailbox (forwarded 2026-11-24) |
| stack-up 3498-A.xlsx | the design layer stack of the readout board | `stackup_3498A/` (this folder) |
| Bertrand Mehl, email 2026-12-14 | the stack-up used for the production (copper and dielectric thicknesses, materials), and his answers to our annotated sheet | `stackup_3498A/bertrand_reply_2026-12-14/`; compared with our assumptions in `stackup_3498A/README.md` |
| Production Gerbers (2025-05-23) | pads, strips, vias, pillar artwork, resist outline | `MX17_Geant/design/gerbers/readout_pcb` |
| Feb 2026 n_TOF logbook, May 2026 logbook and status, March 2026 status talk | prototype ("Detector 0") behaviour, repairs at GDD, floating mesh, injection circuit | `~/PycharmProjects/MX17_Documentation/` |
| Bench run configurations (`run_config.json`, field `description`) | who bulked each board and when, and what was seen | `$cosmic_bench/<dir>/<run>/run_config.json` |
| Cosmic_Bench_DAQ_Control git history (Oct–Nov 2025) and `define_detectors.py` | the small RD5 test boards: plain, strip and grid resistive patterns in ESL and Saral pastes | `~/PycharmProjects/Cosmic_Bench_DAQ_Control` |
| Thomas, emails 2025-10-30 and 2025-11-26 | test-beam planning, mesh-wrinkle tests, boards received | CERN mailbox |
| Dylan's stream of consciousness | the history and the failure modes as he saw them | Claude Hub note "Paper I v2 Feedback", §3 |
| Our measurements | active area, passivated bands, currents, bow, per-chamber defects | Paper I v2 §4.5, §10, App. B, E |
| Saclay microscope photos (75 TIFs, Sep 2025 – Jun 2026, copied from Stephan 2026-12-15) and the Saclay CLAS12 X0 workbook | board, resist, bulk and mesh close-ups with stage position and pixel size; a layer-by-layer x/X0 template | `microscope_2026-12-15/README.md`; files on EOS `x17/mx17_construction/` |

Not reachable from this session: Dylan's own Google Docs (the Drive connector is Alexandra's account) and Granola
(no account). Email search on the hub is by subject only, so threads without a telling subject may be missing.

## 1. Timeline

| when | what | source |
|---|---|---|
| before 2025 | The n_TOF X17 proposal planned µRWELL detectors for the TPC. Beam tests of CERN µRWELL prototypes did not work out ("logistical issues" in the March 2026 talk). | [D], March talk |
| spring 2025 | Pierfrancesco Mastinu asks Thomas Papaevangelou (CEA Saclay) for Micromegas; Stephan Aune designs them. | [D] |
| 2025-03-14 | Design deck "MMX17 – Multiplex Micromegas for X17", v1: 400 × 400 mm², 0.78 mm pixels joined into 512 X + 512 Y strips, 30 mm drift, plain resistive layer of ~5 MΩ/□ with an HV contact on four lines around the active area, one DREAM card (512 channels) per detector through multiplexing cards. | [S] deck |
| 2025-03-19 | Stephan asks CERN MPT (Rui De Oliveira) for: design advice, Gerbers of the readout board, the insolation mask and the multiplexing boards, production of ~8 boards (two without Kapton) and the multiplexing cards. Saclay does the resistive screen printing (on the Kapton already pressed on the boards), the bulk and the integration and test. | [Q] |
| 2025-03-27 | Offer 3498-A: 8 boards, 475 × 475 mm, 400 × 400 mm² active, 6 copper layers, 530 µm total with ~68 µm copper, ~270 000 vias, Ni/Au on top for contact connection, no copper on the bottom, 8 weeks lead time. Item 2: M1/M2/M4 multiplexing cards, ~450 × 50 mm, 4 layers. | [Q] |
| 2025-05-23 | Date in the production Gerbers. | [G] |
| Jul–Sep 2025 | Bertrand Mehl lays out the M1 interface card (MEC8 connectors moved off the GFZ screws), then the M2/M4 versions; drift-field PCBs (28) quoted; Gerbers approved by Stephan 2025-08-28. | [Q] |
| 2025-09-04 | Boards "mx17 1" and "MX17 2" photographed bare at Saclay (pads under the polyimide, no resistive layer yet). Earlier than the November delivery in the paper: prototypes, or part of the eight? | [P] |
| Sep 2025 | Dylan joins (works in earnest from the November beam test). | [D] |
| Oct–Nov 2025 | Small RD5 test boards (128.5 × 154 mm) with the resistive pattern in plain, strip and grid form, in ESL and Saral pastes (`rd5_plein_esl`, `rd5_strip_esl`, `rd5_grid_esl`, `rd5_plein_saral`, ...), tested with Fe-55 and cosmics at Saclay (23–28 Oct) and in the DRD1 SPS test beam (8–22 Nov), next to EIC and µRWELL test detectors. No MX17 prototype was ready for this beam (Thomas, 30 Oct: "if the detector cannot be ready, we can schedule a few days test with one of the EIC detectors"). | [L], email |
| 2025-11-26 | Thomas: all readout boards received; Stephan is running systematic tests to isolate the parameters that cause wrinkles in the mesh. | email |
| Dec 2025 | Plan: chambers for a physics run in February. | [D] |
| Jan 2026 | Production starts at Saclay; February becomes a beam test with one prototype. Prototype ("mx17_1", "Detector 0") on the cosmic bench 27–28 Jan. | [D], [L] |
| 31 Jan – Mar 2026 | February n_TOF beam test with Detector 0 (30 mm drift, Al frame, resistive strips). A second board had its resistive strips disconnected from the HV contact (GDD, 4 Feb). The gamma flash saturates the DREAM; most of the test goes to it (gases, drift gaps of 6 and 30 mm, fields). Detector 0 on the bench: efficient except where resistive strips are broken (no HV) and where an M4 connector edge did not make contact; angular resolution ~2° (hit-based). | [L], March talk |
| Feb 2026 | After the first flash, the mesh is made floating instead of grounded (to try to inject charge against the flash). Not foreseen in the design: Kapton tape all around the active area, one layer under the mesh (to cut the mesh on it) and one on top after cutting; ground brought to the mesh through a circuit. | [S], [L] |
| 2026-04-24 | A board bulked with the resistive strips **horizontal** (along x). "Waves on mesh. Resist strips broken." (bench, 25 Apr, Ar/CF4). This is the detector Dylan remembers with strips "the wrong way". It is none of A–E. | [L] |
| 2026-05-05 | A board bulked with strips **vertical**, ESL paste, **no silver paste** ("Det-3" of the May test). | [L] |
| 6–18 May 2026 | May n_TOF test with two chambers: Det-3 (Al frame, 16 mm adjustable drift, 4 M1 cards, efficient) and Det-4 (30 mm drift, M2 ×2 multiplexing, only a small strip ~50 % efficient). Det-3 sparked; Stephan glued over suspect areas at GDD. Mesh-injection circuit killed by 400–800 V discharges. | [L] |
| 2026-06-12 | Board bulked by Arnaud: "giant pillars on parts of the detector" → **chamber B** (det2). Dylan: pillars too large because the mask shifted during the UV exposure. | [L], [D] |
| 2026-06-15 | Board bulked by Stephan → **chamber A** (det3). | [L] |
| 2026-06-22 | Batch of three bulked by Stephan, including board "C" → **chamber E** (det4) ("a few bubbles, the pillars underneath still there, just no caps") and board "B" → **chamber D** (det7) ("one or two bubbles ... just no caps"). | [L] |
| 2026-06-24 (?) | Board "D" → **chamber C** (det6): lamination redone several times after wrinkles in the first layer; "in the end a column of waves in the mesh and maybe a spot with no pillar caps". | [L] |
| 17–28 Jun 2026 | All five on the Saclay cosmic bench (the data of this paper). | [L] |
| Jul–Aug 2026 | A–D at n_TOF EAR2 (last beam run 224715, 10 Aug); E in the SPS H4 beam. | [L] |

Board letters in the run configurations ("board B/C/D") are **not** the chamber letters of the paper. Only chamber
letters go into the paper.

What we could not establish: which physical boards were re-used between the February, May and June builds (Dylan:
"all of our boards underwent multiple iterations of serigraphy, bulking, debulking during 2026"), and whether the May
Det-3 board is the June chamber A.

## 2. Design choices, with the reasons

1. **One readout plane with 2D pixels ("2Dp") rather than a 2D resistive readout ("2Dr").** [S] With a single tracking
   plane the readout must give X and Y from one avalanche. The usual 2Dr solution reads X and Y from two copper strip
   layers below the resistive layer, through ~75 µm of insulator (Kapton and glue), with a narrow (~100 µm) top strip
   and a wide lower strip. It has the least copper. Its drawback is the X/Y charge share when the resistive layer is
   made of strips: the copper strips perpendicular to the resistive strips get many hits (~10?) and the parallel ones
   few (~3?) [S, his question marks]. The 2Dp solution puts square copper pads on top, each joined by its own via to an
   X or a Y strip below. It needs more copper (to fill the vias; the plain copper is about the same) and one via per
   pad: 512 × 512 = 262 144 vias. Rui De Oliveira (CERN MPT) validated the fabrication. Its advantage is the same
   response in X and Y, which was first meant for a plain resistive layer. No time for R&D on 2Dr strip sizes.
   Measured: X and Y collect the same charge to < 3 % (Paper I §8.1).
2. **The pixel pattern ("2Dp-spread").** [S] In the CAST-type 2Dp ("2Dp-diag"), X and Y strips run along the
   diagonals. Each pad then has two identical neighbours, and diagonal neighbours of the same strip can be linked on
   the pad layer, which halves the vias, but the edges of a square are hard to fill. In 2Dp-spread the strips run along
   x and y, and no two adjacent pads belong to the same strip: an Xn pad has two Xn−1, two Xn+1, two Ym and two Ym+1
   neighbours. This maximises the cluster size and makes 512 vertical and 512 horizontal strips easy to route to the
   edges. In the Gerbers this is a checkerboard of X and Y pads [G].
3. **Resistive Micromegas.** Protection against discharges at a pulsed, high-intensity facility (Paper I §1). [D]
4. **Resistive strips rather than a plain resistive layer.** [S][D] The plain layer was the first choice (X/Y
   symmetry). The aim is at least 1 MΩ/□ between the HV contact and any point of the resistive layer under the mesh.
   With the HV contact all around the active area, the plain layer came too close to the HV contact where the mesh
   first sees it: even with some passivation the resistance between HV and mesh was too low, so current leaked and
   flowed through hot spots. A plain pattern with ~15 mm strips all around for the HV connection was planned, but the
   screen for it came from the supplier with the wrong pattern and there was no time to re-order. **[S: "explain ???"
   — the reason is still to be written.]** A striped screen made for another project (TomoMu) was used instead: 100 µm
   wide strips on a 488 µm pitch [S, "tbc"] over 50 × 50 cm², taped down to a 40 × 40 cm² printable area. *(2026-12-16: that screen has a 683 µm pitch, MultiGen v4, and made the
   January–May print only. Stephan [email 12-16]: our own screen came inverted, good pitch but strips too thin, so he used
   the M-Cube one. The June print, which chambers A–E carry, is 486 on 780 µm (adopted by Dylan 2026-12-16). `microscope_2026-12-15/FINDINGS.md` §10.)* CLAS12 buries
   its resistive strips over 15 mm to reach the same value, ATLAS NSW over up to ~100 mm [S]. The strip ends are
   covered by photoresist during the bulk process over 20 mm on each side [S]. Dylan: strips were already used in the
   ATLAS NSW and CLAS12 and in muon-tomography projects, so they were better understood [D, "fact check"]. Measured:
   the passivated bands are 17.9–20.4 mm over the five chambers (18.0 and 18.7 mm on A) [M].
5. **Strip direction.** [S][D] The resistive strips are passivated in one direction only (top and bottom, the y ends),
   to keep the horizontal (x) direction fully efficient: the chambers sit side by side at n_TOF. In x there is no HV
   bus on the first and last resistive strip, so the strips run the full 40 cm with nothing to passivate there.
6. **Number of DREAM channels** [S, "fifth choice"]. The design read 512 channels per chamber through ×2 or ×4
   multiplexing cards (M2, M4) and a full-readout card (M1). The data of this paper were taken with full readout:
   M1 cards, 1024 channels per chamber, no multiplexing (Dylan, 2026-11-24: "We used M1 cards in the end"; 2026-12-16:
   "we went with no multiplexing"). The board was built so that multiplexing remained an option. It was not used
   because of the multiplicity of the γ flash (Dylan's note of the 15 December meeting).
7. **The overall constraint** [S][D]: four (goal five) chambers in about one year. No R&D or long tests were possible,
   so every choice had to be made quickly from known techniques.

## 3. The chamber, layer by layer (target side first)

| layer | value | status | source / note |
|---|---|---|---|
| entrance window | Mylar 60 µm, aluminised on one side with 0.2 µm (200 nm) of Al, the Al facing away from the chamber | [S], relayed by Dylan 2026-12-16 | replaces 40 µm Mylar |
| gas gap | 5.0 mm between the window and the cathode, **flushed by the chamber gas** (Dylan, 2026-12-17: "There should be some gas flow to the 5mm window, as we see the outer mylar inflate when we pump gas.") | CAD; flushing [D] | spec.py |
| drift cathode | Kapton 50 µm with 9 µm of copper on one side | [S], relayed by Dylan 2026-12-16 [≠] | Dylan: "Should just be one side and I think 9um, whatever was in the Overleaf paper ... he confirmed". Stephan's test-report outline says "Double copper drift + mylar window"; Dylan's statement is used. Which side faces the drift gas is assumed |
| drift gap | 30.000 mm design (Al frame is the spacer). Measured: A 28.19 ± 0.19 mm (geometric) and 28.4 ± 0.3 mm (velocity × duration); B 31.4, C 29.4, D 29.4, E 29.5 mm (velocity × duration); all geometric gaps agree within 1.5 mm. The windows were built by hand [D] | CAD, [M] | §5.1 |
| drift HV | some drift cathodes could not go above 800 V | [D] 2026-11-25 | |
| field cage | 4 PCBs 408.4 × 1.62 mm (1.6 mm FR4 + 17 µm Cu); three 5 mm copper rings on a 10 mm pitch at 5–10, 15–20, 25–30 mm above the mesh, bare FR4 between and next to the mesh; top ring on the cathode by a pogo pin; ~1 GΩ resistors soldered ring to ring and bottom ring to the ground wire: three on A, C, D (2.74–3.02 GΩ), two on E (1.95 GΩ), none on B | CAD, Dylan 2026-12-16, [M] | `FIELD_CAGE.md`, spec.py |
| mesh | Asada MS-400/19 (400 wires per inch, 19 µm wire, 45 µm opening, 49 % open), **calendered to 23 ± 1 µm** (middle calender, 42 µm as woven), 0.0071 g/cm² (derived); 1.2 × 20 m rolls from Stephan, who gave "45/19 calendered to 20 µm". **Stainless steel, grade not known** (Dylan, 2026-12-16: "I don't know the steel, but it's stainless I think?") | Dylan 2026-12-14 (Asada catalogue), [S] | replaces the P2 placeholder (48 µm opening, 38 µm, uncalendered). An earlier version of this row said AISI 316; no primary source gives that grade (ledger §9.8) |
| mesh tension | **About 12 N/cm**, with wiggle room in the text (Dylan, 2026-12-16). Nominal ~8 N/cm gave waves; 2 N/cm was fine but hard on the CLAS12 stretching bench [S]. Stephan's notebook gives 11 N/cm for chamber A and for batch boards A and B, 9 N/cm for batch board C on an "old" mesh, and 15 N/cm for D4 | [D] [≠] notebook | `stephan_bulklab_notes_2026-12-08/TRANSCRIPTION.md` |
| amplification gap | 150 µm: two Dynamask layers (2 × 75 µm) laminated, the mesh on them, one more Dynamask layer (75 µm) on top | [S], confirmed by the pillar Gerber | |
| pillars | **2026-12-20: the Gerber is the wrong mask (ledger §0c). Measured with tracks: triangular grid, 4.49–4.50 mm spacing, effective diameter 1.0–1.5 mm. The dot diameter of the real mask is open (Stephan).** Superseded: Ø 0.6 mm on a 4.68 mm grid (85 × 85), the bulk-mask Gerber taken at face value: decided by Dylan, 2026-12-16** ("probably take the gerber at face value"). Pillars can come out larger than the mask, depending on the exposure, and the top can be larger than the middle and the bottom (UV exposure gradient, washing in development) [D]. Stated limits, not the model: Stephan's note gives Ø 500 µm on a 5 mm pitch; the microscope (June 2026 bulk) gives 0.69 mm across the flat top of the cap, 1.05 mm across the dark ring, footprint 0.75–1.0 mm; Stephan's labels "top 940", "bot 670" measure an edge we cannot identify. Our microscope reading (flat top, wider footprint) and Dylan's (wider top) disagree [≠]. Cut through a Nov 2025 pillar: 220–245 µm thick, mesh 130–150 µm from one face | [D] [G]; [S], [P] | `microscope_2026-12-15/FINDINGS.md` §4. Geant4 had 0.88 mm in 7d345c6 (an error, fixed in dd2d556) |
| resistive strips | **Microscope, June 2026 (two boards): 486 ± 5 µm wide at the foot, 294 µm gaps, 780 ± 3 µm pitch = the pad pitch, with a pad via in the middle of each gap.** The same pitch is found on the bare copper HV bus, where there are no pads. Both earlier values are wrong: Stephan's 100 µm on 488 µm (tbc; 488 fits the measured *width*) and our 550 µm on 800 µm (memory). The Jan–May 2026 boards had another print with a pitch smaller than the pads: 680 ± 3 µm, ~200 µm (Jan) then ~295 µm (Apr–May) wide | [P]; [S] vs [D] superseded | `microscope_2026-12-15/FINDINGS.md` §3 and `fig_strips_vs_pads`. **Adopted for A–E by Dylan on 2026-12-16**: A, B and E show none of the 683 µm beat of the Jan–May print (§10). Table 1, Fig. 3 and the Geant4 geometry carry it |
| resistive paste | ESL ("hard") on A–E; Saral ("soft") tried first. **No silver paste on any of the June chambers A–E** (Dylan, 2026-12-16) | [S][D] | §4 below |
| strip thickness, sheet resistance | About 10 µm thick (Stephan, relayed by Dylan 2026-12-16; never measured after curing). **No sheet-resistance value is decided for the papers.** Stephan: about 3 MΩ/□, ± 40–50 %. All boards were sanded before integration (Dylan, 2026-12-16). Multimeter readings at production with the two-bar probe, in MΩ and not per square (June 2026, 9 points per board; Stephan 2026-12-16): before sanding PCB 4 2.5 ± 0.5, PCB 1 4.5 ± 0.5; after sanding PCB 4 3.1, PCB 6 3 ± 0.5, PCB 2 4; sanding (notebook): Cif + brush, 4000 grit in two directions, 50 °C 20 min (his earlier note says 800 paper [≠]). Probe: two 40 mm bars ~19 mm apart, across the strips, so paste (MΩ/□) = reading × 1.17 ± 0.18 (geometry, coverage, contact resistance): 4.0 ± 0.7 MΩ/□ after sanding (3.4, 3.4, 4.6; our derivation). Charge spread, mean of five chambers: 3.6 ± 0.7 MΩ/□ (our derivation; the earlier 2.9 left out E). `sheet_resistance_2026-12-16/README.md` proposes 3.7 ± 0.5 (3.8 before the 486/780 conversion of 12-17); that is an analysis proposal, not Dylan's decision. The older 1.1–2.0 from the charge spread is retired | [S] notebook; derived | `stephan_bulklab_notes_2026-12-08/TRANSCRIPTION.md` |
| HV contact of the resistive strips | copper bus on L3: **30 µm Cu (9 → 30) + ~5 µm Ni + ~0.1 µm Au** [B]; Dylan chose Bertrand's numbers on 2026-12-16. Stephan's estimate, ~39 µm Cu with ~2 µm Ni, is not used [≠]. The 10 µm paste meets the copper at the side of the step, not on top [S, via Dylan]. The bright region in the HV-contact photos is the bus (Dylan). No side view of the step exists (Dylan, 2026-12-16) | [B] [D] | |
| insulator under the strips | 25 µm UBE Upisel polyimide + 28 µm EM-528 prepreg = 53 µm nominal. Whether 28 µm is before or after the resin flows into the pad gaps is not known (20.8 µm over the pads if after). Our response model assumed 50 µm Kapton + 25 µm glue (70.5 µm effective); the production stack gives 44–58 µm effective. | [B] | `stackup_3498A/README.md` |
| L3 top copper | 9 µm plated to 30 µm, Ni/Au (about 5 µm Ni, 0.1 µm Au); connectors and the resistive-layer contact; **no copper inside the active area** | [B][G] | |
| L4 pads | 9 µm foil plated to 30 µm (± a few µm); 0.68 mm squares on 0.78 mm (512 × 512) | [B][G] | |
| dielectric | 100 µm EM-370 prepreg (2 × 50) | [B] | |
| L5 Y strips | 17 µm ("can be less than 17 µm with the preparation for the gluing"); Ø 0.50 mm lands + 98 µm bus | [B][G] | |
| dielectric | 100 µm EM-370 core | [B] | |
| L6 X strips | 17 µm (same remark) | [B][G] | |
| dielectric | 100 µm EM-370 prepreg (2 × 50) | [B] | |
| L7 | 9 µm foil plated to 30 µm; only the 0.65 mm via lands under the pads ("only for the vias") | [B][G] | the "GND" of the design sheet is wrong |
| dielectric | 28 µm EM-528 prepreg + 25 µm UBE Upisel | [B] | |
| L8 bottom | no copper ("the copper is removed during the production") | [B] | |
| **board total** | **530 µm** by the production stack-up and by the offer (500 µm in the active area, where L3 has no copper). The mechanical CAD has a 1.70 mm body. **Nothing fills the difference: only the 5 mm Rohacell is glued directly under the board** (Dylan, 2026-12-17 afternoon: "Only the rochelle was glued directly under the board"). In the STEP file the space between the Rohacell top and the frame bottom is 1.600 mm, a generic board thickness; the screws clamp flange, frame, board and Rohacell toward the plate, so the stack closes by 1.17 mm and the drift gap and window-to-mesh distance do not change. Stephan's notebook (p. 81) agrees: "C collage sur rohacell" | [B]; [D] | Geant4 uses 0.53 mm directly on the Rohacell since 2026-12-14 |
| vias | Ø 0.25 mm, L3→L4 and L4→L7, one per pad, a land on every layer crossed; "not filled but blind" (Bertrand, L3→L4 row). **The pad vias (L4→L7) are not filled either: open, plated barrels** (Dylan, 2026-12-17). The barrel plating, 20 µm, is assumed | [G][B][D] | |
| board face | 470 × 470 mm in the Gerber analysis; the offer says 475 × 475 mm. The mismatch is not explained | [G] vs [Q] [≠] | |
| behind the board | Rohacell 5 mm, **glued directly under the board** (Dylan, 2026-12-17; grade not known; whether the back foil is bonded to the Rohacell is not known); back foil Mylar 60 µm with 0.2 µm Al on one side, Al facing away from the chamber [S, relayed by Dylan 2026-12-16; was 25 µm without Al]; Al plate 8 mm with a 402 × 402 mm aperture (nothing behind the active area) | CAD / [?] | "Readout on rohacell" [S] |
| front end | M1 cards on the board edge (pogo pins onto the connector pads, MEC8 outputs), DREAM; 1024 channels per chamber, no multiplexing; Hitachi and Samtec cables, about 1.5–2 m long (Dylan, 2026-12-16) | CAD, [D] | |

The 1.70 mm against 0.53 mm question is settled. The board is 0.53 mm (2026-12-14), and nothing fills the rest of the
CAD's slot (Dylan, 2026-12-17): the Rohacell is glued directly under the board.

## 4. Production at Saclay, and what went wrong

### Process (Stephan's list, with the problems found)

1. **Resistive screen printing** on the Kapton already pressed onto the board.
   - Saral ("RS soft paste"): did not hold at the contact with the copper HV pads. The printed strip broke at the step
     down from the copper HV contact to the board [D]. Silver glue at the contact was needed [S].
   - ESL ("hard paste"): held without silver glue. Brittle, and very hard to remove if the board has to be re-bulked
     (Saral comes off easily) [S][D]. ESL could be sanded (800 paper, both directions, in his note; 4000 paper in his
     notebook [≠]) to remove resistive spikes, which spark, and to help the pillars attach [S]. All the June boards
     were sanded before integration (Dylan, 2026-12-16).
   - Repair: paint the strip/copper interfaces with silver paste and cover with Kapton tape [D]. It worked only some
     of the time, and silver is known to migrate in the field and grow conductive "pillars" towards the mesh until it
     shorts, so its long-term behaviour is doubtful [D]. These repairs were made in January 2026. None of the June
     chambers A–E has silver paste (Dylan, 2026-12-16).
2. **Bulk**: lamination of 2 × 75 µm Dynamask, the stretched mesh, 1 × 75 µm Dynamask; UV exposure through the
   pillar mask (maximised, 20 min, so that the first layer on the Kapton polymerises under the mesh); development
   (chemical spray from below, rinse in de-ionised water); curing at 145 °C in 10 °C steps [S].
   - **Waves in the mesh** appear when the bulk is heated to cure the photoresist. Several tests on the tension: nominal
     ~8 N/cm gives waves; ~2 N/cm works but is hard to do on the CLAS12 stretching bench; 12 N/cm works but puts more
     stress on the pillars (some lost on some detectors). Dylan (2026-12-16): the final tension was about 12 N/cm,
     with wiggle room in the text. Stephan's notebook gives 11 N/cm for chamber A and for batch boards A and B, 9 N/cm
     for batch board C on an old mesh, and 15 N/cm for D4 [≠].
   - **Photoresist waves** at lamination can make pillars fail. Before the mesh is added, the process can be stopped
     and restarted; after, a photoresist wave only loses the top pillar caps, and the gap is kept by the pillars under
     the mesh [S]. (The June bench notes "bubbles ... pillars underneath still there, just no caps" are this.)
   - **Pillars**: smaller is better for dead area, but they attach less well. Ø 500 µm on a 5 mm pitch [S]. The bulk
     Gerber has Ø 0.6 mm on a 4.68 mm grid, and that is the value we use (Dylan, 2026-12-16).
     *Superseded 2026-12-20: that Gerber is not the mask that was used (ledger §0c).*
     Development time was kept short to avoid losing pillars. The drawback: the last detectors were not completely
     developed, leaving photoresist residue under the mesh in bands (the spray develops in bands), with ~50 %
     efficiency there [S]. Dylan: over-development can also weaken and break pillars [D].
   - **Mesh detachment** [D][S]: patches of ~1–10 cm diameter where the mesh is not held, seen by eye as a "wavy"
     mesh; caused by the mesh tension against the board with some pillars failing to hold the two. Not fully
     understood; still present on the last chambers.
3. **Floating mesh** (after February) [S]: Kapton tape all around the active area, under and over the cut mesh; ground
   brought to the mesh through a circuit (failed on one detector). Dylan's wording (2026-12-16): the meshes were built
   floating to give access to them, and otherwise grounded explicitly with jumpers at the corners.
4. **HV test in the clean room** (class 100 000) [S]: goal 900 V with I < 1 µA; thermal camera to find hot spots;
   washing to remove photoresist residue.
5. **Integration** in the clean room (dust).

### What each chamber came out as

| chamber | bulked | what was seen at production | what we measure |
|---|---|---|---|
| A (det3) | 15 June, Stephan | — | uniform; 92.9 % / ~95 % efficient, ~1° |
| B (det2) | 12 June, Arnaud | "giant pillars on parts of the detector" (mask shifted in the UV exposure [D]) | uniform; 91.3 % |
| C (det6) | ~24 June, Stephan | lamination redone after wrinkles; a column of waves in the mesh, maybe a spot without pillar caps | discharges over the whole area |
| D (det7) | 22 June, Stephan (batch of 3) | one or two bubbles, pillar caps missing there | discharges; poorly mounted X readout card |
| E (det4) | 22 June, Stephan (batch of 3) | a few bubbles, pillar caps missing there | broken resistive strips: 11 non-amplifying bands, 62 % of the area (App. E) |

Dylan's summary [D]: one ideal chamber (A), one that works well (B), three with problems of varying size, all three
probably with some broken resistive strips (obvious on E). The process works, as A shows, but the Saclay bulk lab has
not yet mastered it: each step has some probability of failing, and the yield was about one good chamber in five.

## 5. Disagreements and open questions (to Stephan unless noted)

1. ~~Resistive strip width and pitch~~ **Settled 2026-12-16 (Dylan): 486 µm on 780 µm for A–E**, from the microscope photos of the June boards and the absent 683 µm beat on A, B and E. The Jan–May strips are the M-Cube (TomoMu) screen, 683 µm. For the record only: was a new screen made for 8–10 June?
2. **Pillars: REOPENED 2026-12-20 (ledger §0c).** Which mask film was used, with which dot diameter and spacing? ~~Decided 2026-12-16 (Dylan): Ø 0.6 mm on 4.68 mm, the bulk Gerber at face value.~~ Also open, for Stephan: what do his labels "top 940" and "bot 670" measure? (The photos give 0.69–1.05 mm depending on the edge.)
3. ~~Readout board and the 1.70 mm slot~~ **Settled.** Bertrand 2026-12-14: the board is 0.53 mm. Dylan 2026-12-17:
   nothing fills the rest of the CAD's slot; only the 5 mm Rohacell is glued directly under the board.
4. Insulator above the pads: answered by Bertrand 2026-12-14, 25 µm UBE Upisel + 28 µm EM-528 prepreg. Still open [to
   Bertrand, if a follow-up is sent]: is 28 µm the thickness before or after pressing? (The pad vias are not filled:
   decided by Dylan 2026-12-17. Only the barrel plating thickness is unknown, 20 µm assumed.)
5. ~~Drift cathode~~ **Answered 2026-12-16 (Stephan, via Dylan): 50 µm Kapton, 9 µm of copper on one side.**
6. Why the plain-pattern screen was wrong ("explain ???" in his note).
7. Resistance values of the strips: the bulk-lab readings arrived (direct multimeter readings in MΩ; Stephan: about 3 MΩ/□, ± 40–50 %). **No value is chosen for the papers** (for Dylan).
8. Board history: which boards were re-printed or re-bulked, and how many times, before June.
9. Field cage: **mostly answered 2026-12-16** (`FIELD_CAGE.md`: rings from the CAD, assembly from Dylan, chain from the currents). Still open: chamber B's chain (never fitted, or removed?), the missing link in chamber E's chain, and the resistor value.
10. Rohacell grade, and whether the back foil is bonded to the Rohacell (the attachment of the Rohacell is decided: glued directly under the board, Dylan 2026-12-17; the back foil is answered: 60 µm Mylar + 0.2 µm Al, Al facing away).
13. Sanding grit: 800 (his note) or 4000 (his notebook)?
14. Mesh steel grade (stainless; no source gives the grade).
11. The Nov 2025 RD5 tests: is there a written result (plain vs strip, ESL vs Saral)? Only the run configurations are in
    our repositories.
12. [Dylan] Can the µRWELL history be cited (a note or talk), or should the paper only say the tracker was redesigned?
