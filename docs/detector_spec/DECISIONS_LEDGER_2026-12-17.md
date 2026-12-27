# Ground-truth ledger of the MX17 detector description (2026-12-17)

## What this file is, and how to use it

This file is the reference against which every document, the Geant4 header and the papers are audited. It was built
on 2026-12-17, after a Geant4 header was given 0.88 mm pillars although Dylan had decided on 2026-12-16 to take the
0.6 mm Gerber mask at face value. That error came from a plan table that was older than his decision. For this reason,
this ledger is built from primary sources only, and it records the date of every statement.

The sources, in order of authority:

1. **Dylan's own words.** These are the `user` messages of the Claude Code transcripts (both accounts, the nTof_x17 and
   lnl_x17 projects; the MX17_Geant and MX17_Full_Geant projects have no transcripts on disk). Transcripts on disk start
   on 2026-11-18. They are quoted with the time in UTC and the first 8 characters of the session id. Dylan's own hub
   notes are also used: `~/.claude-hub/notes/dylan/archive/Stephan Paper Discussion Dec 15 26.md` (his notes of the
   15 December meeting with Stephan; only the free text below the question list is his) and
   `archive/Paper I v2 Feedback.md` (his "stream of consciousness" of 25 November).
2. **Collaborators' statements as recorded in the repo**: Stephan Aune [S], Bertrand Mehl [B], Stephan's bulk-lab
   notebook (`stephan_bulklab_notes_2026-12-08/TRANSCRIPTION.md`, transcribed by Claude, not yet checked by Stephan).
   Several of Stephan's statements reached us through Dylan's messages; they are marked "Stephan, via Dylan".
3. **Measurements, CAD and Gerber facts** recorded in `docs/detector_spec/`, as supporting evidence.

Not used as authority (these are what will be audited): `REWORK_PLAN_2026-12-16.md`, `RESISTIVE_STRIPS_REWRITE.md`,
`CHANGES_2026-12-14.md`, `HANDOFF.md` files, `spec.py`, paper text and assistant summaries. Where a value below comes
only from an assistant analysis, the status says so.

Status words:

- **DECIDED**: Dylan stated the value or told us to adopt it.
- **STATED**: a collaborator stated it (Stephan, Bertrand), and Dylan has not overruled it.
- **MEASURED**: measured in our data or on the microscope photos.
- **CAD / GERBER / LOGBOOK**: read from the CAD, the production Gerbers, the run configurations or the notebook.
- **DERIVED**: computed by an analysis session from the above. It is not a decision.
- **ASSUMED**: a modelling assumption with no source.
- **OPEN**: no primary source settles it.

Times are UTC (Dylan's local time is UTC+1). "S/" below means "session id prefix".

---

## 0. Decisions of 2026-12-17 afternoon (Dylan, S/edd8bcff)

- **Slot:** only the 5 mm Rohacell is glued directly under the board; nothing else fills the CAD's 1.70 mm slot.
- **Pad vias: NOT filled.** "We have already established that pad vias are NOT filled -- please update this everywhere such that the question never comes up again."
- **Window gap is flushed:** the outer Mylar inflates when gas is pumped.
- **Chamber distance:** the value the analysis suggests (239.6 / 239.1 mm); ask Dylan if it conflicts with anything.
- **n_TOF library:** per-chamber measured drift gaps, best-estimate gas pressure, Ar/iso 90/10, 5e9 neutrons. **Not started now.**
- **Paper I gas (later the same afternoon):** "Use 95/5 Ar/Iso for all of Paper I, don't worry about what actually happened at n_TOF." Every Paper I simulation and number uses Ar/iC₄H₁₀ 95/5 at 1 atm.
- **Back foil and the bow (same message):** "There is no way a 60 um mylar sheet has any bearing on the bowing. We don't know how well the Rohacell was glued so please don't assume it's perfect." So the bow model carries no back-foil skin, and the Rohacell glue spans fully glued to not glued.
- **Chamber distance** is an n_TOF question and does not enter Paper I.
- **Priority:** "for today I only want to run simulations analysis on things that will affect Paper I. DO NOT START ON N_TOF ANALYSIS. We need to finish Paper I first."

## 0c. The bulk-mask Gerber is the wrong mask (Dylan, 2026-12-20)

Dylan, 2026-12-20, after the pillar study: "we clearly must have the wrong mask gerber. Please record this everywhere and
put a block on the paper (don't publish, though can still work) until we resolve it. I trust your analysis for grid and the
fact that the microscope and analysis give similar diameter is a good sign."

| item | status since 2026-12-20 |
|---|---|
| `3498A_bulk.gbr` (Ø 0.600 mm on a square 4.680 mm grid, 7225 pillars) | **Not the mask of chambers A to E.** Do not quote its grid, its 85 × 85 count or its 1.3 % coverage for these chambers |
| Pillar grid, A to E | **Triangular, 4.49 to 4.50 mm between neighbours** (nominal probably 4.5 mm), one pillar per 17.5 mm². MEASURED with tracks on all five chambers (bench, and SPS for E); accepted by Dylan |
| Pillar diameter, as made | Effective (charge-absorbing) diameter MEASURED with tracks: A 1.25, B 1.43, C 1.51, D 1.27, E 1.04 mm (E at the SPS 0.96). Shadowed area 4 to 10 %. One June 2026 photo from below shows a solid pillar of 0.76 mm inside a photoresist film of 1.25 mm under the mesh |
| Diameter of the dots on the real mask | **OPEN.** 0.6 mm is known only for the wrong Gerber. Question for Stephan |
| Geant4 header and response constants | Still the wrong grid (Ø 0.6 mm, square 4.68 mm). **Not changed**: no replacement is decided. The error is about 1.3 % against 4 to 10 % of dead gap |
| Paper I and the technical report | **Publication blocked** until this is resolved: `papers/PUBLICATION_BLOCK.md`. Work on the text continues |

Evidence: `detector_rnd/pillars/report.html`. This section overrides the pillar rows of §0b, §3 and §9 below.

## 0b. Decisions of 2026-12-18 (Dylan, relayed through session 70b2ec9e)

| item | decision |
|---|---|
| Pillars in Paper I | Main paper: "0.6 mm on the mask, slightly wider as made" (one table row). The technical report gives the mechanism: the UV dose is largest at the top, the developer washes more away at the bottom, so the top is wider. The pillar-shape conflict of §9.2 is closed. The model stays at 0.6 mm. |
| Board bow (Paper I) | The plate model is a ballpark estimate with a large uncertainty. The edge on the bench may only have been taped (Dylan's guess, not a measurement). The glue of the Rohacell is unknown, from perfect to none. The back foil plays no part. |
| Chamber B's field-cage rings | n_TOF detail, not in Paper I. |
| X neighbour asymmetry (old T6 §xasym) | Cause (registration of the resistive strips) in the technical report, T2. Position factor K = −0.77 ± 0.13 and the cost of the symmetric model in Paper II §4. K is an empirical data-on-data regression and does not depend on the strip geometry. No later study gives another K. |
| Paper names | The reconstruction paper (`papers/paper2`) is **Paper II**. The single-time-bias paper (`papers/tpc_mixing_review`) is **Paper III**. "IIa" and "IIb" are retired. |
| Sheet resistance | Settled in another session on 2026-12-18 (commit `e89b480b`): per chamber, the mean of the three charge-spread readings; Paper I quotes chamber A at 4.0 ± 1.0 MΩ/□. |

## 1. Readout board

| item | current value | status | primary source | superseded | notes |
|---|---|---|---|---|---|
| Board total thickness | **530 µm**; 500 µm inside the active area, where the top copper is absent | STATED [B] | Bertrand's production stack-up, 2026-12-14 (`stackup_3498A/bertrand_reply_2026-12-14/`; table in `stackup_3498A/README.md:27-47`). Same 530 µm as offer 3498-A (2025-03-27). Dylan, 2026-12-14T10:28 S/6733c998: "please scrutinize what he sent ... updating everything necessary with the new info" | 1.70 mm (CAD body; Geant4 until 2026-12-14); 528 µm (design sheet, Paper I before 12-14) | Bertrand on the 1.70 mm: "May the 1,7 is the MUX board ?" |
| Layer stack, mesh side down | finish Ni ~5 µm + Au ~0.1 µm (on top copper only) / **L3** top copper 9 → 30 µm, no copper in the active area / **25 µm UBE Upisel** polyimide / **28 µm EM-528** prepreg / **L4 pads** 9 → 30 µm / 100 µm EM-370 prepreg (2 × 50) / **L5 Y strips** 17 µm / 100 µm EM-370 core / **L6 X strips** 17 µm / 100 µm EM-370 prepreg (2 × 50) / **L7** via lands only, 9 → 30 µm / 28 µm EM-528 / 25 µm UBE Upisel / **L8** no copper | STATED [B] | `stackup_3498A/README.md:27-44`; Bertrand's column G: L7 "Only for the vias", L8 "the copper is removed during the production", L5/L6 "can be less than 17 µm with the preparation for the gluing" | L7 "GND" (design sheet); pad copper 34 µm (Paper I) or 26 µm (Geant4); strip copper 26 µm (Geant4) | Gerber layer names L3–L8 are used; the production sheet calls them ltop, L2–L5, Bot |
| Copper plating process | 9 µm foil, plated ("dipped") to 30 µm; the dip can make the deposit asymmetric | STATED (Stephan, via Dylan) | Dylan 2026-12-16T11:10 S/2f48acef: "they order 9um copper foil for the PCBs then fill (dip into copper?) to 30um ... this could lead to asymmetric deposition thickness depending on which side went in first/came out last" | | Agrees with Bertrand's 9 → 30 µm. Dylan (alex account) 2026-12-16T16:21 S/0b21d947 asked whether this could explain the X asymmetry: a hypothesis, not a finding |
| Insulator between resistive strips and pads | **25 µm Upisel + 28 µm EM-528 = 53 µm nominal**; 44–58 µm effective (DERIVED) | STATED [B]; range DERIVED | `stackup_3498A/README.md:36,93-109` | 50 µm Kapton + 25 µm acrylic glue = 70.5 µm effective (response model); 25 + 25 = 50 µm (Paper I) | Whether 28 µm is before or after the resin fills the pad gaps is OPEN (20.8 µm over the pads if after) |
| The "1.70 mm slot" under the board in the CAD | **Nothing fills it. Only the 5 mm Rohacell is glued directly under the board.** The CAD module draws a 1.70 mm body where the 0.53 mm board sits; the CAD space between Rohacell and frame is 1.600 mm, a generic board thickness | **DECIDED** (Dylan, 2026-12-17 afternoon S/edd8bcff) | CAD (`MX17 2026 v1.3 05 06 2026.stp`); Bertrand: "May the 1,7 is the MUX board ?"; Dylan 2026-12-17T10:47 S/edd8bcff: "What exactly is the 1.7mm slot under the board? Is this just from the 3D model? Do you think it could have just been wiggle room for a larget board if needed? If we slotted the current board into the design, where would the empty space be? Would it be a mechanical problem?" | Geant4 used a 1.70 mm board until 2026-12-14 | **Settled 2026-12-17 afternoon S/edd8bcff:** "Only the rochelle was glued directly under the board, but we should already be accounting for that 5mm." Notebook p. 81 (`TRANSCRIPTION.md:68`): "C collage sur rohacell" (board C glued on the Rohacell), which is evidence on the attachment |
| Pads | **0.68 mm squares on a 0.78 mm pitch, 512 × 512**, a checkerboard of X and Y pads ("2Dp-spread") | GERBER; [S] for the pattern | `CONSTRUCTION_DOSSIER.md:87-92,136` | | |
| Readout strips | **512 X (L6) + 512 Y (L5)**, read without multiplexing: **1024 channels per chamber** through M1 cards | GERBER; DECIDED (M1) | Dylan 2026-11-24T16:02 S/9cb47494: "We used M1 cards in the end"; 2026-12-16T09:08 S/2f48acef: board "build modularly with pads for readout boards such that we could optionally multiplex ... (though we went with no multiplexing)". Hub note of 15 Dec: "Choose not to due to multiplicty of gamma flash" | design: 512 channels per chamber through M2/M4 cards | Hub note gives the reason: the multiplicity of the gamma flash |
| Vias | Ø 0.25 mm drill, one per pad, plated L4 → L7 ("Plated 4–7"), a land on every layer crossed (0.50 mm on L5/L6, 0.65 mm on L7); L3 → L4 vias "not filled but blind" | GERBER; STATED [B] | `CONSTRUCTION_DOSSIER.md:146`; `stackup_3498A/README.md:59-60` | | Bertrand wrote "not filled but blind" on the L3 → L4 row only. **The pad vias are NOT filled** (open, plated barrels): DECIDED, Dylan 2026-12-17 afternoon S/edd8bcff: "We have already established that pad vias are NOT filled". Barrel plating 20 µm is ASSUMED |
| Board face and active area | 400 × 400 mm² active; board 475 × 475 mm in the offer, 470 × 470 mm face in the Gerber analysis | [Q] offer; GERBER | `CONSTRUCTION_DOSSIER.md:47`; `stackup_3498A/README.md:79` | | Small mismatch, offer vs Gerber, not explained |
| Gerber revision | Gerbers of 2025-05-23 | GERBER; OPEN whether they are the production revision | `stackup_3498A/README.md:73-92` (copper areas agree on the inner layers to < 0.2 dm² after a border offset) | | Bertrand did not answer |
| Designer and maker | Designed by Bertrand Mehl at the CERN MPT workshop and produced there | DECIDED (wording) | Dylan 2026-12-16T09:08 S/2f48acef: "Say boards were designed by Bertrand at MPT workshop at cern and were produced/ordered from there" | | |

## 2. Resistive strips and their HV contact

| item | current value | status | primary source | superseded | notes |
|---|---|---|---|---|---|
| Strip width and pitch (chambers A–E) | **486 ± 5 µm wide (at the foot) on a 780 ± 3 µm pitch** (the pad pitch); gaps 294 µm | MEASURED; **DECIDED** | Dylan 2026-12-16T18:30 S/edd8bcff: "Ok, I think we should lock in the new resistive strip pitch and width. Please look through everything and update all to the new specs." Measurement: `microscope_2026-12-15/FINDINGS.md:17-20` (two June boards). Stephan's notebook, 10 June: "Micro → largeur piste 466 µm [?, could be 486]" (`TRANSCRIPTION.md:21`) | 550 µm on 800 µm (earlier session memory, no source); 100 µm on 488 µm (Stephan's note, "tbc", now read as the M-Cube v1 readout); 683 µm pitch, ~200 µm (Jan) and ~295 µm (Apr–May) wide = the M-Cube (TomoMu) screen of the Jan–May boards | Dylan had first said (12-16T14:10 S/10fec6dc) "We'll follow up on Stephan's next email to be sure about the resistive mask", then locked it at 18:30 without that answer |
| Registration | **Gaps over the pad centres** (a pad via in the middle of every gap) | MEASURED | `microscope_2026-12-15/FINDINGS.md:17-19` | | Dylan's lock-in names "pitch and width" only. Registration was carried along by the session; it is not in Dylan's words |
| Which screen | June print: a screen with 486 on 780 µm, which no document names. Jan–May print: M-Cube MultiGen v4 screen, 683 µm | MEASURED; Stephan's email does not cover June | Stephan's email 2026-12-16 (summary in `FINDINGS.md:266-300`): first own screen came inverted, good pitch, strips too thin; then the M-Cube screen. Dylan 2026-12-16T11:10 S/2f48acef: "I think we had originally used the TomoMu screens but must have switched to our own new screen for June, though waiting on Stephan to confirm" | | Whether a new screen was used on 8–10 June stays OPEN, for the record only |
| Strip direction and passivation | Strips run along y; passivated (covered by photoresist) at the two y ends only; x is fully active | [S][D] | `CONSTRUCTION_DOSSIER.md:108-110`; Dylan's note of 25 Nov (`Paper I v2 Feedback.md`, §3): "We chose to passivate in the y direction ... in the x direction the strips were parallel to the HV copper strip" | | |
| Why passivate | To keep a large enough resistance between the HV contact and the active mesh area, so that there are no discharges | DECIDED (wording) | Dylan 2026-12-16T09:08 S/2f48acef: "To ensure a large enough resistance between HV contact and active mesh area so we don't get discharges?"; hub note 15 Dec: "Explain passiviation better" | | |
| Passivated length | **17.9–20.4 mm** measured over the five chambers (18.0 and 18.7 mm on A); Stephan: 20 mm on each side | MEASURED; STATED [S] | `CONSTRUCTION_DOSSIER.md:104-107` | Dylan's note of 25 Nov: "something like 1cm (double check this)" | Dylan himself asked for a check; the measurement replaces his 1 cm |
| Strip thickness | **about 10 µm** | STATED (Stephan, via Dylan) | Dylan 2026-12-16T12:14 S/2f48acef: "height of resist is roughly 10 um"; hub note 15 Dec: "Resistive is 10 um thick" | | Thickness after curing was never measured |
| Paste | **ESL** ("hard") on A–E; Saral ("soft") tried earlier | [S][D] | `CONSTRUCTION_DOSSIER.md:131,159-163`; Dylan's note of 25 Nov | | |
| Silver paste | **None on any of the June chambers A–E** | DECIDED | Dylan 2026-12-16T09:08 S/2f48acef: "We have no silver paste in any of the June detectors -- I don't know if that was known/documented but it is confirmed now." Hub note 15 Dec: "No silver paste in good detectors" | Jan 2026 repairs used silver paste (photo "strip in silver") | |
| Sanding | **All PCBs were sanded before integration**; sanding raises the resistance. Notebook: Cif + brush + 4000 paper in two directions, oven 50 °C 20 min | DECIDED (all sanded); LOGBOOK (recipe) | Dylan 2026-12-16T11:48 S/2f48acef: "All PCBs were sanded before integrating."; 11:10: "some later are after sanding which increases the resistivity". `TRANSCRIPTION.md:22` | Stephan's earlier note: 800 paper | 800 vs 4000 grit is a conflict between two Stephan sources (section 9) |
| Sheet resistance | **Per chamber (DECIDED 2026-12-18, Dylan, S/9d3565a3): the mean of the three charge-spread readings (pass 1, joint X+Y, third neighbour), uncertainty = their spread (≥ 12 %) ⊕ 5 % on K: A 4.0 ± 1.0, B 2.9 ± 0.4, C 2.8 ± 1.0, D 2.3 ± 0.3, E 5.6 ± 0.7 MΩ/□; boards quoted only as probe-converted MΩ/□ ("keep with the converted values only"). Paper I quotes chamber A; the technical report gives all three readings "for full transparency".** No single paste value decided by Dylan. Stephan: about 3 MΩ/□, ± 40–50 %. Notebook readings are **direct multimeter readings in MΩ, not MΩ/□**: before sanding PCB 4 2.5 ± 0.5, PCB 1 4.5 ± 0.5; after sanding PCB 4 3.1, PCB 6 3 ± 0.5, PCB 2 4. Probe: two bars 40 mm long, 20 mm apart (Stephan); "probably 19 or so" (Dylan, from the photo) | STATED (Stephan, via Dylan); LOGBOOK; DERIVED values below | Dylan 2026-12-16T09:08 S/2f48acef: "around 3 MOhm per square on one of the detectors" (+-50%); hub note 15 Dec: "Resistivity closer to 3 MOhm +- 40%"; alex 2026-12-16T14:19 S/452d9610: "20mm opening and 40mm long"; 14:30: "Looks to me like probably 19 or so, but leave this as uncertainty"; **15:39: "Stephan says these are direct readings from the multimeter for resistance ... I think the uncertainties on the measured values should be a bit higher? 10% seems too good?"** | Dylan 14:30: "the notebook measurement must be in ohms/square rather than raw ohms" (superseded at 15:39 by Stephan's answer); design deck 2025: ~5 MΩ/□ for a plain layer; 1.1–2.0 MΩ/□ from the old charge-spread band (retired) | DERIVED only: probe conversion 4.0 ± 0.7 MΩ/□ (`TRANSCRIPTION.md`), charge spread 3.6 ± 0.7 over five chambers, and "use 3.8 ± 0.5" in `sheet_resistance_2026-12-16/README.md` (3.7 ± 0.5 since the 486/780 conversion of 12-17). That last line is an analysis session's proposal; Dylan did not adopt a paper value |
| HV contact of the strips | Copper bus on L3: **30 µm Cu (9 → 30) + ~5 µm Ni + ~0.1 µm Au** (Bertrand). The 10 µm paste meets the copper **at the side of the step**, not on top. The bright region in the HV-contact photos is the bus | DECIDED (use Bertrand's numbers); STATED (Stephan, via Dylan) for the geometry | Dylan 2026-12-16T11:48 S/2f48acef: "for the copper, let's use Bertrand's numbers if we got them in our latest email from him. Fallback to Stephan's estimate if not." 09:08: "the resistive paste is only 10 um high, it doesn't go in a line from the active area onto the strips, but instead makes contact on the side of the copper". 13:11: "Ok yes the bright regions in all 3 are the bus." | Stephan (via Dylan, 09:08 and hub note): copper ~39 µm with a 2 µm Ni deposit | No side view of the step exists (Dylan 12:14: "we do not have side view of the step") |
| Board-to-chamber map | **A = PCB 2, B = PCB 4, C = PCB 3, D = PCB 6, E = PCB 1** (an inference from the board resistances and the notebook dates, not a written record) | **DECIDED** (Dylan, 2026-12-18 S/9d3565a3) | Dylan 2026-12-18: "I think this is probably the correct matching since it works in both resistivity and timing. Can we go ahead and codify this?" Analysis: `board_matching_2026-12-17/README.md` (best of 24 assignments, χ² 1.4 for 3 dof; the dates exclude the runner-up); paper numbers `board_matching_2026-12-17/paper_numbers.txt`. C = PCB 3 is written in the notebook (page 82) | "Not known and dropped" (Dylan 2026-12-16T11:10 S/2f48acef: "I don't think we'll have any way of knowing which pcb became which chamber, so think we'll have to drop that idea.") | Quote with its caveats: an equally good best match arises by chance in 17 % of trials with the date cut; PCB 5 is never mentioned; PCB 1 has to wait from 10 to 19 June. Stephan could confirm from his records |

## 3. Mesh, amplification gap and pillars

| item | current value | status | primary source | superseded | notes |
|---|---|---|---|---|---|
| Mesh type | **Asada MS-400/19** (400 wires per inch, 19 µm wire, 45 µm opening per the catalogue), **calendered to 23 µm** | DECIDED | Dylan 2026-12-14T15:52 S/6733c998: "we recently found that this is our mesh: https://asadamesh-global.com/en/product-introduction/product_information/hardmesh_type_ms/ and it's the MS-400/19 with 23 um calendering." | Stephan: "45/19 calendered to 20 µm"; P2 placeholder mesh (48 µm opening, 38 µm, uncalendered) | Mesh pitch on the photos 63.5 µm (Nov 2025) and 63.2–65.4 µm (June) agrees with 400 per inch (`FINDINGS.md:186-193`). 0.0071 g/cm² is DERIVED |
| Mesh material | **Stainless steel; grade unknown** | DECIDED ("stainless"); grade OPEN | Dylan 2026-12-16T12:14 S/2f48acef: "I don't know the steel, but it's stainless I think?" | | Paper I v2 text says "AISI 316": that grade has no primary source (section 9) |
| Mesh tension | **About 12 N/cm**, with wiggle room in the text | DECIDED (wording); conflicts with the notebook | Dylan 2026-12-16T11:10 S/2f48acef: "I think the final tension we ended up with was around 12 N/cm ... let's put some wiggle room on that in the text (say around 12)" | Nominal ~8 N/cm gave waves [S] | Notebook: D3 (= A) ~11 N/cm; batch of 19 June (read 17 June until 12-17) A and B 11 N/cm, C 9 N/cm on an "old" mesh; D4 15 N/cm (`TRANSCRIPTION.md:35,41,45`) |
| Mesh grounding | **Built floating, to give access to the mesh; otherwise grounded explicitly with jumpers at the corners** | DECIDED (wording) | Dylan 2026-12-16T12:54 S/2f48acef: "Don't say the "didn't work", just say were built floating to give access, explicitly grounded with jumpers otherwise." | Dylan 12:14: "built with floading meshes for potential gamma flash mitigation schemes at n_TOF which ultimately didn't work, so now they are grounded explicitly on the corners" (wording replaced at 12:54) | |
| Amplification gap | **150 µm**: two 75 µm Dynamask layers under the mesh, one 75 µm layer above | STATED [S]; MEASURED consistent | `CONSTRUCTION_DOSSIER.md:128,167-169`; pillar cut 220–245 µm thick, mesh 130–150 µm from one face (`FINDINGS.md:180-184`) | | |
| Pillar diameter | **REOPENED 2026-12-20, see §0c: the Gerber is not the mask that was used.** Before that: **Ø 0.6 mm, the bulk-mask Gerber taken at face value.** Pillars can come out larger than the mask depending on the exposure, and the top can be larger than the middle and bottom (UV exposure gradient and washing in development; detail for the technical note) | **DECIDED** | Dylan 2026-12-16T12:54 S/2f48acef: "The pillars can be larger than the mask depending upon the exposure. In this case, probably take the gerber at face value." 13:11: "Also make a note that the top can be larger than the middle/bottom due to the top UV exposure gradient and washing in development (this detail should go in technical note)". Restated 2026-12-17T10:37 S/edd8bcff: "I thought we had agreed that pillars were 600um on the mask and could come out a bit larger?" | **0.88 mm** (Geant4 header 7d345c6, 2026-12-17, an error; corrected in dd2d556); Ø 500 µm on 5 mm (Stephan's note); "0.75 to 1.0 mm" (REWORK_PLAN §3.2 before 12-17) | Microscope, June bulk: 0.69 mm across the flat top of the cap, 1.05 mm across the dark ring, footprint 0.75–1.0 mm; Stephan's labels "top 940", "bot 670" (`FINDINGS.md:166-178`). These are a stated limit, not the model |
| Pillar grid | **Triangular, 4.49 to 4.50 mm spacing (§0c).** ~~4.68 mm grid, 85 × 85~~ is the wrong Gerber | MEASURED; accepted by Dylan 2026-12-20 | `3498A_bulk.gbr`; `CONSTRUCTION_DOSSIER.md:129` | 5 mm pitch (Stephan's note) | Covered area 1.3 % at 0.6 mm (DERIVED) |
| Pillar shape in simulation | Straight cylinders | ASSUMED | (Geant4 modelling choice) | | Not reviewed by Dylan |
| Chamber B pillars | "Giant pillars on parts of the detector", because the mask shifted during the UV exposure | LOGBOOK; Dylan | bench run configuration of 12 June; notebook p. 78 "Pb inso → plot + gros"; Dylan's note of 25 Nov: "pillars too large due to a shift of the mask during UV insulation (B)" | | |

## 4. Drift volume: window, cathode, drift gap, field cage

| item | current value | status | primary source | superseded | notes |
|---|---|---|---|---|---|
| Entrance window | **60 µm Mylar, aluminised on one side with 200 nm (0.2 µm) of Al, the Al facing away from the detector** | DECIDED (from Stephan) | Dylan 2026-12-16T09:08 S/2f48acef: "For both the front and back mylar, it's onsided aluminized with 60 um mylar and 200nm of aluminum, facing away from the detector in both cases. Make sure this is updated." | 40 µm Mylar ("40 µm mylar + cathode + 30 mm" in `ntof_tracking/reco/geometry.py`, a code comment) | Chamber B's drift window needs a repair for LNL (Dylan 2026-11-18T23:31, lnl_x17 S/7c701ea9) |
| Back foil | **60 µm Mylar + 0.2 µm Al, one side, Al facing away from the detector** | DECIDED (from Stephan) | same message; hub note 15 Dec: "Back mylar is 60 um one sided with alum facing away" | 25 µm Mylar without Al (old Geant4; "25 µm mylar back skin" in `QUESTIONS_STEPHAN_2026-12-15.md` Q3) | Dylan: "Our back mylar dimensions are off" (09:08) |
| Gas gap between window and cathode | **5 mm** | CAD | CAD: 35.01 mm from the window face to the readout surface; Geant4 `flangeGap_mm = 5` (`rerun/ntof/improve/reaudit/MESH_DISTANCE.md`, "The evidence") | 0 mm (legacy stack, window on the cathode) | **Flushed: the chamber gas reaches it.** Dylan 2026-12-17 afternoon S/edd8bcff: "There should be some gas flow to the 5mm window, as we see the outer mylar inflate when we pump gas." |
| Drift cathode | **50 µm Kapton with 9 µm of copper on one side** | DECIDED (Stephan confirmed what the Overleaf paper had) | Dylan 2026-12-16T12:14 S/2f48acef: "6. Should just be one side and I think 9um, whatever was in the Overleaf paper we were looking at yesterday he confirmed." Paper I v2 then said "a 50 µm Kapton foil clad with copper" | "Double copper drift" (Stephan's test-report outline) | Dylan's words name the copper only. The 50 µm Kapton is what the paper carried, which Dylan says Stephan confirmed |
| Drift gap, design | **30 mm**, set by the aluminium frame | CAD; [S] | `CONSTRUCTION_DOSSIER.md:124`; Paper I v5 §5 | | |
| Drift gap, measured per chamber | **A 28.19 ± 0.19 mm** (geometric) and 28.4 ± 0.3 mm (velocity × duration); **B 31.4, C 29.4, D 29.4, E 29.5 mm** (velocity × duration); the geometric gaps of all five agree with these within 1.5 mm | MEASURED; wording DECIDED | Dylan 2026-11-30T12:22 S/0c38492f: "just say all agree to 1.5mm". Dylan 2026-11-24T12:19 S/a06552c6: "all drift windows are not consistent at 28mm, that's ok. It just means that there's fluctuation in the by-hand construction of these windows ... we can put a range on it." Alex 2026-11-24T10:39 S/77ab5c36: "for different runs it's entirely possible that the drift window itself was swapped" | | On chamber A the gap changes from one mounting to the next (memory `chamber-a-gap-surfaces`) |
| Drift HV limit | Some drift cathodes could not go above 800 V | DECIDED (Dylan's statement) | Dylan, lnl_x17 (alex account) 2026-11-25T20:31 S/41ccdeee: "we found that some of our drift cathodes couldn't go above 800V" | | |
| Field cage boards | **4 boards, 408.4 × 31.6 mm, 1.6 mm FR4 with 17 µm Cu on the gas side** | CAD | `FIELD_CAGE.md:38-59` | | |
| Field cage rings | **Three copper rings, 5 mm wide, on a 10 mm pitch, at 5–10, 15–20 and 25–30 mm above the mesh; bare FR4 between the rings, next to the mesh (0–5 mm) and above the cathode (30–31.6 mm)**. The bands of the four boards are soldered together at each corner | CAD; DECIDED (assembly) | Dylan 2026-11-30T15:43 S/669d24cb: "There are 3 lines per board, top middle bottom ... 4 boards around the edges have small connections on each corner to solder all 3 rings into connection". 2026-12-16T14:45 S/343a9307: "the degrader boards were sectioned into 5mm sections ... it should go copper, no cooper, copper, etc". Hub note 15 Dec: "5mm bands" | Nov 2026 text: bottom ring next to the mesh | Dylan 11-30: "Some slight space between top and bottom copper and the edges". The CAD has 5 mm of bare FR4 next to the mesh (section 9) |
| Top ring contact | **A pogo pin soldered on the top ring presses on the cathode copper**, so the top ring is at HV_drift | DECIDED | Dylan 2026-12-16T14:50 S/343a9307: "for the top ring we solder a pogo pin on to make contact with the drift window copper that slots in from above" | | |
| Resistor chain | Resistors of **about 1 GΩ (~10 % spread)** soldered ring to ring, and from the bottom ring to the ground wire: **three on A, C and D; two on E; none on B** | DECIDED (layout, value); MEASURED (count per chamber, from the currents) | Dylan 2026-11-30T15:43 S/669d24cb: "Top is drift voltage, then 3 ~1 GOhm (like 10% variation I think) resistors: 2 between each of the other two bands and 1 between last band and ground. Can verify this with the current draw". 2026-12-16T14:50 S/343a9307: "the last ring has a wire soldered to it that goes out to ground (maybe another resistor in between? check the currents to know for sure)". Currents: A 2.98, C 2.74, D 3.02, E 1.95 GΩ; B > 100 GΩ (`FIELD_CAGE.md:89-124`) | B "0.336 µA on 17 June" (a config-name mix-up; it was chamber A) | The value printed on a resistor is not known. Which link of E is missing, and whether B's chain was never fitted or removed, are OPEN |

## 5. Frame, back structure, electronics

| item | current value | status | primary source | superseded | notes |
|---|---|---|---|---|---|
| Gas frame | Aluminium, 410 mm aperture; it is the drift-gap spacer | CAD | `FIELD_CAGE.md:40`; Paper I | | |
| Behind the board | **Rohacell 5 mm** (grade unknown), then the back foil, then an **8 mm Al plate with a 402 × 402 mm aperture** | CAD; [S] "Readout on rohacell"; attachment **DECIDED** | `CONSTRUCTION_DOSSIER.md:147`; Dylan 2026-12-17 afternoon S/edd8bcff: "Only the rochelle was glued directly under the board" | | **The Rohacell is glued directly under the board** (decided, see §1 "slot"; notebook p. 81 agrees). Rohacell grade is OPEN, and whether the back foil is bonded to the Rohacell is OPEN. Dylan (figure feedback) doubted that the back Al plate is much longer than the Rohacell |
| Electronics | DREAM, used because it was available (made for trackers, not TPCs; "Not really much issue using DREAM for TPC") | DECIDED (wording) | Dylan 2026-12-16T09:08 and 12:17 S/2f48acef; hub note 15 Dec | | |
| Cables | **Hitachi and Samtec**; about 1.5–2 m between board and electronics, hence a large capacitance | DECIDED | Dylan 2026-12-16T12:17 S/2f48acef: "We used both hitachi and samtec"; 09:08: "the large capacitance of the detector and 1.5/2m cables" | | No measured capacitance exists |

## 6. Gas

| item | current value | status | primary source | superseded | notes |
|---|---|---|---|---|---|
| Cosmic bench, June/July 2026 | **Ar/iC₄H₁₀ 95/5** | DECIDED | Dylan 2026-11-20T12:13 S/620b4911: "The gas on the cosmic bench for June/July was indeed Argon Isobutane 95/5%"; 2026-11-30T15:31 S/669d24cb asks for the label "Ar/Iso 95/5" | | Bench chambers C and D were flushed in series, D first (Dylan 2026-11-30T12:22 S/0c38492f) |
| SPS H4, CO₂ epoch (runs 53–58, run 59 beam part) | **Ar/CO₂/iC₄H₁₀ 93/5/2** (ATLAS NSW) | DECIDED | Dylan 2026-11-20T13:39 S/620b4911: "The gas used was the NSW mixture Ar/CO2/Iso 93/5/2, please update that in all places" | 95/3/2 (notes from 2026-08-02 to 11-20); `Ar/Iso 95/5` in `run_config.json` (stale) | Evidence in `docs/GAS_MIXTURES.md` |
| SPS H4, CF₄ epoch (runs 61–72) | **Ar/CF₄/iC₄H₁₀ 88/10/2** | LOGBOOK | `run_config.json` on EOS, confirmed by A. Kallitsopoulou (`docs/GAS_MIXTURES.md`) | | No Dylan quote found in the transcripts |
| n_TOF production runs | **Ar/iC₄H₁₀ 90/10** | LOGBOOK | repo records (`garfield_sim/CONTAM_9010_SUMMARY.md`); n_TOF run configurations | | No Dylan quote found in the transcripts (they start 2026-11-18). Early n_TOF runs also used Ar/CO₂ 70/30 and Ar/CF₄/iC₄H₁₀ 88/10/2 |
| Water ingress | Most likely permeation through the Mylar windows (plus tubing) | DECIDED (working conclusion) | Dylan 2026-11-30T12:22 S/0c38492f: "this water ingress is likely from permeation of the mylar window ... but this is currently being investigated"; lnl_x17 2026-12-07T11:54 S/cb30ceb4: "we've roughly concluded that most moisture comes in through the mylar windows" | | |
| LNL test gas (plan, not the built chambers) | Ar/CO₂/iC₄H₁₀ 93/5/2; Ar/CO₂ as a cheaper backup | DECIDED (plan) | lnl_x17 2026-12-07T09:40 S/d7a0edd8: "Let's assume we'll use the Ar/CO2/iC4H10 93/5/2"; 2026-12-08T10:06 S/87bc95f0: "NSW gas is ideal but possibly an Ar/CO2 mix could be a cheaper backup" | | |

## 7. Positions, names and conventions

| item | current value | status | primary source | superseded | notes |
|---|---|---|---|---|---|
| Mesh distance from the beam axis at n_TOF | **239.6 mm (A, C) / 239.1 mm (B, D)**, the value the analysis audit suggests (CAD + July survey). The analysis frame still uses 234.6 / 234.1 mm until the n_TOF work resumes | **DECIDED** (Dylan, 2026-12-17 afternoon S/edd8bcff: "Do the chamber distance that the analysis suggests and gives us the best data-driven & consistent results. Ask me if there's a conflict.") | Survey of 30 June (tape measure, front of one aluminium frame to the opposite one, millimetre precision, Dylan 2026-12-27; error of the distance 0.7 mm: `rerun/ntof/holistic2/roles/distance/`): window faces 204.5 / 204.0 mm (40.9 cm A–C, 40.8 cm B–D, halved); CAD: 35.01 mm window face to readout (`rerun/ntof/improve/reaudit/MESH_DISTANCE.md`). Dylan 2026-11-24T15:59 S/d006ab29: "I was also not aware of this distance change, so hopefully this can be explained to me in the next n_TOF tracking session" | | This was "decision 1" of `REWORK_PLAN_2026-12-16.md` §5, decided 2026-12-17 afternoon for the simulation. The n_TOF analysis frame (234.6 / 234.1 mm) moves when the n_TOF work resumes, not now. The κ test does not decide it (added 2026-12-16) |
| Window distance from the target, for diagrams | about 20 cm (the Geant4 SimConfig has 20.4 cm); idealised diagrams use a 30 mm gap and 230 mm to the readout | DECIDED (diagram convention) | Dylan, `Paper I v2 Feedback.md` Fig. 2 item: "use ~30mm as the drift gap ... just do 230 mm" | | Applies to idealised figures only |
| Chamber names | **A = det3, B = det2, C = det6, D = det7, E = det4** (A–D at n_TOF EAR2, E on the bench and at SPS H4) | DECIDED (2026-11-03) | memory `public-chamber-names.md`; the transcript of 11-03 is no longer on disk | | Board letters in run configurations ("board B/C/D") are not chamber letters |
| Terminology | "resistive strips", never "stripes" | DECIDED | memory `feedback_resistive-strips-not-stripes` | | |
| X17 lifetime in simulations | **Include the lifetime in all future simulations.** Value τ = 4.9 ± 1.2 ps (arXiv:2612.11335) as the baseline, with the prompt case next to it | DECIDED (include); literature (value); convention (baseline + prompt) | Dylan, lnl_x17 2026-12-09T17:17 S/bc620d66: "Can we plan to incorporate this into all of our future simulations and estimations? I think we should plan to run some new geant4 sims for this". Hub meeting note 15 Dec: "Days are prompt X17 ... with τ = 4.9 ps probably conservative" | prompt only | "Baseline with prompt next to it" is the convention written into CLAUDE.md by a session; Dylan's words ask only to include the lifetime |

## 8. Geant4 library

| item | current value | status | primary source | superseded | notes |
|---|---|---|---|---|---|
| Library size | **5 billion neutrons** | DECIDED | Dylan 2026-12-17T10:47 S/edd8bcff: "Sure let's do 5 billion neturons" | 1 billion (the session's proposal) | |
| "Decision 3": produce the new library at all | **Yes, 5e9 neutrons, but NOT now: Paper I first, no n_TOF analysis today.** Library settings decided: chamber distance as above, **the measured drift gap of each chamber** (Dylan worries the gap may differ mounted vertically at n_TOF against horizontally on the bench: recheck later), **the best estimate of the gas pressure** | DECIDED (Dylan, 2026-12-17 afternoon S/edd8bcff) | Same message also asks "What is decision 3?" Decision 3 was "Do we produce the new Geant4 library?" (assistant message 2026-12-17T02:49) | | Dylan chose the size at 10:47 while asking what decision 3 was, then settled the settings and the timing in the afternoon. The slot question no longer holds the production back (§1: nothing fills the slot) |
| Geometry the library must carry | Everything in sections 1–5 above; in particular pillars Ø 0.6 mm, board 0.53 mm, strips 486 on 780 µm, mesh MS-400/19 at 23 µm, windows 60 µm Mylar + 0.2 µm Al outside, field cage 3 × 5 mm rings of 17 µm Cu | from this ledger | | 0.88 mm pillars (7d345c6) | The header's own commit history is not a primary source; audit it against this ledger |
| Modelling assumptions not reviewed by Dylan | Pillars as straight cylinders; ring copper replaces the top 17 µm of FR4 rather than sitting on it | ASSUMED | assistant message 2026-12-17T02:49 S/edd8bcff, "Risks nobody has reviewed" | | |

---

## 9. Conflicts between primary sources

1. **Pillar size** (superseded by §0c, 2026-12-20). Dylan decided to model the 0.6 mm Gerber mask. Stephan's note gives Ø 500 µm on a 5 mm pitch. The
   microscope gives 0.69 mm across the flat top of a June cap and 0.75–1.0 mm across the footprint. The model follows
   Dylan; the other numbers are stated limits.
2. **Which end of a pillar is wider.** Dylan (2026-12-16T13:11) says the top can be larger than the middle and bottom.
   Stephan's file labels agree ("top 940", "bot 670"). However, our microscope reading (`FINDINGS.md` §4) has a 0.69 mm
   flat top and a wider footprint. The technical-note text must not mix the two readings. We do not know which edge
   Stephan's labels measure.
3. **Mesh tension.** Dylan: about 12 N/cm, with wiggle room. The dossier attributes 12 N/cm for all five chambers to
   Stephan. Stephan's own notebook gives 11 N/cm (chamber A and batch boards A and B), 9 N/cm on an old mesh (batch
   board C) and 15 N/cm (D4).
4. **HV-contact copper.** Stephan (via Dylan): about 39 µm of copper with 2 µm of Ni. Bertrand: 30 µm Cu, about 5 µm Ni,
   0.1 µm Au. Dylan chose Bertrand's numbers (2026-12-16T11:48).
5. **Resistive strip screen.** Stephan's email of 2026-12-16 describes an inverted own screen, then the M-Cube screen
   (683 µm). The June boards measure 486 µm on 780 µm, which is neither. His notebook of 10 June reads "466 µm" (or 486)
   for the strip width, which supports the measurement. Dylan locked 486 on 780 µm.
6. **Sheet resistance.** Stephan: about 3 MΩ/□ ± 40–50 %. Probe conversion (DERIVED): 4.0 ± 0.7. Charge spread
   (DERIVED): 3.6 ± 0.7. An analysis README proposes 3.7 ± 0.5 (3.8 before the conversion was redone for 486/780 on 12-17). For the papers Dylan decided on 2026-12-18 to quote each chamber's mean of the three charge-spread readings (row "Sheet resistance"; corrected 2026-12-21); no single paste value is decided.
   Dylan's own 14:30 reading (notebook in Ω/□) was overruled at 15:39 by Stephan's answer (direct readings in Ω).
7. **Board thickness against the CAD.** The board is 0.53 mm (Bertrand). The CAD draws 1.70 mm. **Settled by Dylan
   2026-12-17 afternoon: nothing fills the difference; only the 5 mm Rohacell is glued directly under the board.** In
   the STEP file the space between the Rohacell top (z 271.247) and the frame bottom (z 272.847) is 1.600 mm, a generic
   board thickness, and the 1.70 mm board solid overlaps the frame by 0.1 mm. The 32 long screws clamp the window
   flange, the frame, the board and the Rohacell toward the plate, so with the 0.53 mm board the stack closes by
   1.17 mm. The drift gap and the window-to-mesh distance are set by the frame and do not change.
8. **Mesh steel grade.** Paper I v2 says AISI 316. Dylan says "stainless I think" and that the grade is not known. No
   primary source gives 316.
9. **Passivated length.** Dylan's note of 25 November said "something like 1cm (double check this)". Stephan says
   20 mm. The data give 17.9–20.4 mm.
10. **Sanding grit.** Stephan's earlier note: 800 paper. His notebook: 4000 paper.
11. **Field-cage bottom band.** Dylan (2026-11-30) described "some slight space" between the outer bands and the board
    edges. The CAD has 5 mm of bare FR4 between the mesh and the bottom ring. Dylan's 2026-12-16 description (5 mm
    sections alternating copper and no copper) agrees with the CAD.
12. **Cathode copper.** Stephan's outline says "double copper drift". Dylan relays one side, 9 µm, confirmed by Stephan.
13. **Window and mesh distance at n_TOF.** The analysis places the mesh at 234.6 mm, the CAD and survey at 239.6 mm.
    Decided 2026-12-17 afternoon: 239.6 / 239.1 mm for the simulation; the analysis frame moves when the n_TOF work
    resumes.
14. **Board size.** The offer says 475 × 475 mm; the Gerber analysis uses a 470 × 470 mm face.

## 10. Open items (no primary source settles them)

For Dylan:

- ~~Chamber distance~~ and ~~decision 3~~: decided 2026-12-17 afternoon S/edd8bcff (rows above).
- ~~**Sheet resistance quoted in the papers**~~: decided 2026-12-18 (Dylan, S/9d3565a3, commit `e89b480b`): per chamber, the mean of the three charge-spread readings, A 4.0 ± 1.0, B 2.9 ± 0.4, C 2.8 ± 1.0, D 2.3 ± 0.3, E 5.6 ± 0.7 MΩ/□ (row "Sheet resistance" above; restated as Dylan's D6 in `papers/paper2/PLAN_2026-12-21.md`). No single paste value is decided. Line corrected 2026-12-21 (Paper II update WS5).

For Stephan (from records only; no new measurement is possible):

- ~~The 1.70 mm slot~~ and ~~the window-gap flushing~~: settled by Dylan 2026-12-17 afternoon S/edd8bcff.
- Rohacell grade; whether the back foil is bonded to the Rohacell; overpressure on the bench and at n_TOF.
- Mesh steel grade.
- Which chambers had photoresist residue; which link of chamber E's resistor chain is missing; whether chamber B's
  chain was never fitted or was removed; the resistor value.
- Whether a new screen (486 on 780 µm) was used on 8–10 June (for the record only).
- Sanding grit, 800 or 4000.
- **Which mask film was used for the June bulks, its dot diameter and its spacing (§0c; blocks Paper I).**
- What his pillar labels "top 940" and "bot 670" measure.

For Bertrand:

- Whether the 28 µm of EM-528 is the thickness over the pads after pressing.
- ~~Whether the pad vias are open~~: NOT filled (Dylan 2026-12-17 afternoon S/edd8bcff). Still unknown: the barrel plating thickness.
- The EM-370 grade and resin content; whether the Gerbers of 2025-05-23 are the production revision.

Dropped by Dylan:

- ~~The map of PCB number to chamber (2026-12-16T11:10).~~ Taken up again and adopted on 2026-12-18 (§2, board-to-chamber map).
