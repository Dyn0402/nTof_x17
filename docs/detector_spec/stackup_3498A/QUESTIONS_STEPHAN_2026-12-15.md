# Readout board 3498-A: what we learned and what to ask Stephan (meeting of 2026-12-15)

Bertrand Mehl sent the production stack-up of the readout board on 2026-12-14. The board is 0.53 mm thick, and 0.50 mm
inside the active area. We had assumed 1.70 mm from the mechanical CAD. This page lists what changed and the questions
that the new numbers raise. The questions are ordered by how much the answer changes a number of ours. Each question
names the number that it changes.

The detectors are gone, so every question asks for something Stephan knows or has on record. None asks for a new
measurement.

**Status on 2026-12-17.** The answers that came back after the meeting (through Dylan on 2026-12-16) are marked in
place below. What is decided, stated or still open is in `../DECISIONS_LEDGER_2026-12-17.md`, which is the reference.

## What changed, in one table

| quantity | before | with the production board | where |
|---|---|---|---|
| board thickness in the active area | 1.53 mm of laminate (1.70 mm body) | 0.50 mm | `README.md` in this folder |
| material behind the gas | 1.26 % X0 in the Geant4 board | 0.63 % X0 | `MX17_Geant/reports/board_2026-12-14/REPORT.md` |
| energy an electron of 7 MeV leaves in the board | 576 keV | 210 keV | same |
| scattering behind the board at 8 MeV | 11.3° | 7.6° | same |
| chamber signal in the simulation | 8.72 keV in the drift gas | 8.73 keV, unchanged | same |
| insulator between resistive strips and pads | 70.5 µm effective | 53 µm (44 to 58) | `README.md` |
| capacitance of the resistive layer | 0.50 µF/m² | 0.64 µF/m² (0.59 to 0.76) | `MX17_Geant/design/report/PRODUCTION_INSULATOR_2026-12-14.md` |
| prompt charge captured by the pads | 0.853 | 0.860 (0.850 to 0.875) | same |
| sheet resistance inferred from the charge spread | 1.4 to 2.6 MΩ/□ | 1.1 to 2.0 MΩ/□ (1.0 to 2.2); retired on 2026-12-16 | same |
| capacitance of one readout strip | 121 to 138 pF | 134 to 147 pF | `capacitance/REPORT.md` |
| direct pulse on a neighbouring strip | 1 to 2 % | 2 to 2.5 % | same |
| bending stiffness of the board | 7.4 N·m | 0.30 N·m | `MX17_Geant/mechanics/pcb_bow/REPORT.md` |
| dish from 3 mbar of overpressure | 0.25 to 0.44 mm | 1.1 mm (0.5 to 1.6) | same |
| measured dish, for comparison | 1.2 to 2.3 mm | 1.2 to 2.3 mm | bench bow maps |

The reconstruction does not use any of these numbers, so no track or angle changes. The γ-flash headline results do
not change either.

## 1. How the board is held (decides the bow)

With a 0.50 mm board and the Rohacell glued to it, the gas overpressure explains part of the dish (0.5 to 0.9 mm at
3 mbar, against 1.2 to 2.3 mm measured). Two inputs remain unknown. They are the overpressure and the way the board
edge is held.

1. ~~What fills the 1.70 mm slot of the CAD?~~ **Settled by Dylan, 2026-12-17 afternoon:** nothing; only the 5 mm
   Rohacell is glued directly under the board ("Only the rochelle was glued directly under the board"). Stephan's
   notebook, p. 81, agrees ("C collage sur rohacell").
2. ~~How is the Rohacell attached to the board?~~ **Settled by Dylan, 2026-12-17: glued directly under the board.** The
   bonded rows of the bow model apply (0.68 mm at 3 mbar on the nominal edge).
3. **Is the mylar on the back of the Rohacell bonded to it?** The skin is most of the bending stiffness of the
   Rohacell. *(The foil itself is answered: 60 µm Mylar with 0.2 µm Al on one side, the Al facing away from the
   detector, not 25 µm (Stephan, via Dylan, 2026-12-16). Whether it is bonded is still open.)*
4. **Does the gas frame bottom on the board, or does it ride on the O-ring? How tight are the screws, and do they pass
   through clearance holes in the board?** This sets whether the board edge can slide in its plane. An edge that
   cannot move gives 0.87 mm at 3 mbar, a free edge gives 1.38 mm.
5. **What overpressure did the chambers run at, on the bench and at n_TOF?** A bubbler height or a memory of how much
   the window bulged is enough. The nominal model needs 3.6 mbar for 1.2 mm and 8.6 mbar for 1.7 mm.
6. **Did the bulked boards curl when they were free, before mounting?** The mesh at about 12 N/cm sits 0.4 mm above the
   middle of the board and bends it. A free board would curl by a few centimetres in our estimate.
7. **Where does the mesh end, relative to the 402 mm aperture of the support plate?** And is 12 N/cm the tension
   before or after the 145 °C cure? *(Dylan, 2026-12-16: the final tension was about 12 N/cm, with wiggle room.
   Stephan's notebook gives 9 to 15 N/cm on single boards.)*

## 2. The insulator and the resistive strips (decide the response model)

8. **Was the sheet resistance of the resistive strips measured on these boards, per square or per strip end to end?**
   This is the one number the charge-sharing model cannot get from the data. The data fix the product of the sheet
   resistance and the capacitance only. We infer 1.1 to 2.0 MΩ/□.
   *(Partly answered 2026-12-16: Stephan says about 3 MΩ/□, ± 40–50 %. His notebook has direct multimeter readings
   in MΩ on a two-bar probe. The 1.1–2.0 band is retired. No value is chosen for the papers.)*
9. *(Settled 2026-12-16 by Dylan, without his answer: 486 µm on 780 µm for A–E. See `../microscope_2026-12-15/FINDINGS.md` §10.)*
   **Resistive strip width and pitch.** The paper says 100 µm on 488 µm "to be confirmed", and some figures still
   draw 550 µm on 800 µm. Your microscope photos of June 2026 (pcb1 on 10 June, a bulked board on 18 June) give 486 µm
   wide strips on a 780 µm pitch, the same pitch as the pads. The photos of January to May give a 680 µm pitch. Is the
   488 µm of your note the strip width, and do all five chambers carry the June print?
10. **Strip thickness after curing, and the paste (grade, supplier).** *(Partly answered: about 10 µm (Stephan, via
    Dylan, 2026-12-16), never measured after curing; ESL paste on A–E. The grade is still open.)*
11. For Bertrand: **is the 28 µm of EM-528 the thickness over the pad faces after pressing?** If the resin fills the
    100 µm channels between the 30 µm pads, 20.8 µm is left over the pads. This is the whole width of our bracket
    (44 to 58 µm effective).
12. For Bertrand: **what is the plating thickness in the barrels of the pad vias?** We assume 20 µm, which gives
    0.055 % X0 for the barrels (a row of the Paper I material table since 2026-12-14). *(Whether the pad vias are
    filled is settled: they are not filled, Dylan 2026-12-17.)*
13. For Bertrand: **which EM-370 grade, and what resin content do the prepregs have?** We need the permittivity (we
    use 3.2 to 3.8 for EM-528 and 4.1 for EM-370) and the radiation length (the Geant4 model has 16.9 cm, the paper
    table 19.4 cm).

## 3. Mesh (changes the material next to the gas)

14. **Mesh: settled on 2026-12-14.** It is Asada MS-400/19 (19 µm wire, 45 µm opening, 400 wires per inch) with the
    23 µm calender. This agrees with Stephan's "45/19", and the thickness is 23 µm and not 20 µm. The Geant4 model had
    four times too little steel and is corrected (`MX17_Geant/reports/mesh_2026-12-14/REPORT.md`). One point is left:
    **the catalogue does not give the steel grade. Is AISI 316 right?** *(Dylan, 2026-12-16: "it's stainless I
    think". The grade is still open; no primary source gives 316.)*
15. **Is the mesh of chambers A to E floating or grounded at the board?** *(Answered, Dylan 2026-12-16: built
    floating to give access to the mesh, otherwise grounded explicitly with jumpers at the corners.)*
16. **Pillars — REOPENED 2026-12-20, blocks Paper I:** which mask film was used for the June bulks, with which dot
    diameter and spacing? The tracks show a triangular 4.5 mm grid, so the Gerber below is not it. Old question: Ø 500 µm on 5 mm, or Ø 0.6 mm on the 4.68 mm grid of the Gerber? *(Decided by Dylan,
    2026-12-16: Ø 0.6 mm on 4.68 mm, the Gerber at face value. Pillars can come out larger than the mask. Still open,
    for Stephan: what his labels "top 940" and "bot 670" measure.)*

## 4. Electronics (changes the noise and cross-talk estimate)

17. **What is the capacitance of the connector, the flex and the cable between the board and the FEU?** The pedestals
    imply 205 to 280 pF in total at the amplifier input, and the strip is 134 to 147 pF of that.
18. **Is there any record of a strip capacitance or of a test-pulse response on these boards?** Every capacitance we
    quote is computed.

## 5. Paper I questions that are still open (from the notes in the draft)

19. Window: 60 µm? Aluminised on one side or both, and which side faces the gas? *(Answered, via Dylan 2026-12-16:
    60 µm Mylar, 200 nm Al on one side, the Al facing away from the detector.)*
20. Cathode: copper on both sides ("double copper drift")? How thick? *(Answered, via Dylan 2026-12-16: one side,
    9 µm, on 50 µm Kapton.)*
21. Field cage: ring width, height, pitch and the resistor chain. **Answered 2026-12-16 from the CAD and by Dylan** (`../FIELD_CAGE.md`). Still open: was chamber B's chain missing or never fitted? Which link of chamber E's chain is missing (E draws 2/3 of the others' current)? What value are the resistors?
22. ~~Is the 5 mm space between the window and the cathode flushed by the gas?~~ *(Settled by Dylan, 2026-12-17: yes;
    the outer mylar inflates when gas is pumped in.)*
23. Rohacell grade, and the back foil (thickness, aluminised or not). *(Back foil answered: 60 µm Mylar + 200 nm Al,
    Al facing away. The Rohacell grade is still open.)*
24. Which boards were re-printed or re-bulked before June, and how often? What distinguishes A and B from C, D and E?
25. Which chambers had the developing residue? Do chamber E's bands of broken strips match a production step?
26. Are there bulk-lab records (resistances, HV-test currents per board, photos), and a written result of the small
    board tests of October and November 2025?
27. The ~19 mm dead band at each y end: is it the covered region where the resistive strips end? *(Answered: the
    strips are passivated by photoresist over 20 mm at each y end (Stephan); we measure 17.9–20.4 mm.)*
28. For Bertrand: are the Gerber files of 2025-05-23 the production revision?

## What we cannot answer from the data

- The bench overpressure was never recorded, so the share of the dish that comes from pressure stays open unless
  Stephan remembers it.
- The existing bow maps cannot separate pressure from a built-in shape of the board.
- No measured capacitance or injection data exist for these boards. For the sheet resistance only Stephan's
  production multimeter readings exist (direct readings in MΩ on a two-bar probe).
- Every Geant4 production made before 2026-12-14 has a thicker board. The chamber signal is not affected. Simulated
  energies and scattering behind the chamber are affected, and we have estimated the size but not rerun the analyses.
