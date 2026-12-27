# Physics review of the EAR2 room model

> **Corrected on 27 December:** the height y = -262 mm of the B4C target below is wrong. The target stood at the height of the capsule, y = -15 +- 25 mm, and the white cap was not in the beam. See `../round2_2026-12-27/README.md`.

Scripts: `ray.py` (exact ray through parts), `beam.py` (rays near the axis), `budget.py` (material from the capsule, output `budget_as_is.txt`, 20 July,
4000 directions), `hang.py` (four-photo fit). `changes.json` holds material, density and note changes only (21 parts).
`proposals.json` holds geometry changes for the owners. Neither has been applied. Both build together (639 parts).

## Problems, ranked by effect on the background

1. **The helium gauge stands in the beam (owner: cables).** `he3_gauge` is a solid steel cylinder with 64 g/cm2 on the axis. With the beam at the
   frame origin 55-62 % of the beam hits it. A joint fit of four photos of 22 July puts the body at (0, 543, 74) mm, +-6 mm per
   axis (lower end 5, 508, 70; upper end -4, 577, 79). Its nearest edge is then about 57 mm from the axis, and the beam ends near 22 mm. The body is probably hollow. Its mass is not known.
2. **The lead stack cuts the beam (owners: pile, lead).** `pf_pb_stack`, the pipe foot and the window are on the photo axis (1, -16). The FLUKA
   collimator is on (0, 0). The bore radius is 20 mm, so 43-48 % of the beam (beam at the origin) (Gaussian of 21-24 mm FWHM, or disc of 16-19 mm radius)
   meets 45 cm of lead. With both on one axis the loss is 0 for the discs and 8-15 % for the Gaussians. All beam-line parts need one axis. Which
   offset is right is not settled: the photos give z = -16 +- 7 mm for the pipe, the capsule sits at (-12, -6). n_TOF's March 2026
   FLUKA has a tapered bore, 27 to 37 mm in diameter, over 50 cm.
3. **The plug above the collimator has the wrong materials (owner: lead).** Weiss 2015 has 0.12 m of lead right after the exit. The model has the same
   120 mm as borated PE (`fluka_plug_bpe_disk`, `_neck`). The 167 kg `fluka_plug_lead_ring` is drawn in the ADD-2 section (p. 13) and in n_TOF's
   updated FLUKA as the metal lid of the vessel, not lead. The last 0.4 m of the core should be B4C (Weiss, Table 2).
4. **Dropping `fluka_plug_lipe` left an empty layer of about 122 mm (owners: lead, pile).** The plug ends at y = -1677 (plate) and the Li-PE disc starts at
   -1555. Either the collimator column is about 140 mm too low (+-30), or the Li-PE is 220-230 mm thick. Sources for a shallow exit
   (60-120 mm below the floor): ADD-2 section with our photos, 2017 drawings, Weiss. Sources for a deep one (200-217 mm): 2017 survey, FLUKA. The talks give
   both 10-11 cm and 22 cm for the Li-PE. Not averaged, not changed. The empty layer is wrong in either case.
5. **Missing hydrogen and metal near the capsule (owners: cables, arms).** The ribbon and signal cables under the chambers are not in the scans and are visible in
   many photos. Also missing: PMT glass, base and mu-metal of the plastics (only a 62 g plastic shell each), the liquid in the expansion bottles, and the
   liquid PMT mass (0.1 kg is a guess). We have no measured mass for any of them. A comparable 29 mm tube (ET 9828B) weighs 55 g without base or shield.
6. **MX17 boards had no copper (changed).** Pads, strips and via lands average 41 um of copper. The board is 0.122 g/cm2 and 0.55 % X0, not 0.098 and
   0.31 %. Still missing (owner: arms): the back foil (60 um Mylar + 0.2 um Al) and the mesh (0.0071 g/cm2 of steel). Both are in the ledger.
7. **Beam windows and SiMon2 (owner: pile).** n_TOF replaced the Al windows by Kapton (Dec 2025): changed for `pf_window`. The LiF + Mylar foil of SiMon2 is also in the beam
   and is missing. The valve and flanges between the floor and the lower pipe are drawn as a smooth tube.
8. **Dump liner (owner: lead).** The disc at the top of the liner is 50 mm of lead (Weiss): changed. The B4C cylinders inside the liner are missing.
9. **B4C target is there twice on 14 July (owners: arms, pile).** `target_b4c` lies inside the window flange. `pf_target_disc` lies on it. Drop the first.

## Material from the capsule, up to the hall walls

| direction | g/cm2 | what dominates |
|---|---|---|
| each arm, centre | 6.8 | liquid 2.5, plastic 2.1, carbon-fibre cans 0.8, SiPM wall 0.9, chamber 0.15, capsule 0.36 |
| corner D-A | 15.7 | chamber gas frame 5.7, post 3.4, support 3.1, flange 1.9 |
| towards the rack | 24 | rack as a filled box 20.5 |
| NIM stand | 29 | crate as a filled box 27 |
| column W | 32, and 124 through `photo_lift_block` | column 22; the block is an assumed solid steel cube |
| down, on the axis | 1.7 to the plug | capsule wall and window only |
| down, 20 deg to E | 70 to the floor slab | lead slab 53, Li-PE 11, BPE 5 |
| up, on the axis | 1.7 to the dump | capsule wall and window only |

- The arms are believable. The liquid and the plastic dominate. The chamber is light, as it should be.
- Averaged over all directions and without the `fluka_*` parts: Al 6.3, Pb 3.5, Fe 1.6, steel 1.0, all hydrogenous materials about 2.7 g/cm2.
- Racks, crates and cable trays are smeared boxes. Their mean mass is reasonable, but a single ray through them is not.
- Air is not in the scans. It adds 0.12 g/cm2 per metre, so 0.25-0.55 g/cm2 to the walls. It fills the 1.62 m between the two beam windows.

## Masses and materials

- 30 x 30 profile: 0.9 kg/m, equal to the catalogue (3.1 cm2). Columns: 34 kg/m for the profile. Listed 90 x 180 heavy profiles are 11.7 and 17.1 kg/m, so two
  side by side are 23-34 kg/m. The model is at the upper end.
- NIM crate 27.7 kg and rack 97.5 kg are plausible. An empty Wiener 6021 crate is listed at 13-14 kg. No datasheet value for a loaded one.
- Pile BPE and Li-PE were 5-10 % lighter than in n_TOF's own FLUKA: changed to 1.0 and 1.06.
- `materials.py` (lead): X0 of PVT scintillator is 43.90 (43.79 is polystyrene), glass 28.17, G10 33.0. PDG concrete is 2.30. All minor. Kapton, B4C and LiF are missing.
- `photo_yellow_cylinder` has no mass and is invisible to scans. `photo_white_drums` (434 kg of solid PE) guesses the content.
- `he3_capillary` is aluminium in Dylan's note of 15 October, steel in the model: changed. It is coiled in the photos, straight in the model.

## Set-up against the ledger

Agree: mesh at 239.6 / 239.1 mm, 60 um window, 5 mm window gap, 50 um Kapton + 9 um Cu cathode, 0.53 mm board, Rohacell, capsule (-12, -35, -6) with 7 deg lean, pinwheel
signs, A east, B south, C west, D north. The drift gap is the CAD 30 mm. The tracks give A 27.7, C 29.1 and D 26.7 mm.

## Floor height and flight path

1.51 m above the floor and 19.5 m do not contradict each other (an inference from documents). From the target centre the floor is at 18.16-18.40 m in three sources, which
puts the station at 19.67-19.91 m. The time-of-flight scale is different: the capture group's 18.87 m at the chamber flange gives 19.42 m, and the 2025
resonance calibration gives 19.51-19.55 m. So 19.5 m is good to about 0.1 m as a time-of-flight length. No source states it for our station.

## Time line

- 13 July, not 14: the liquid cells of A and D and their trays, and the stand with the NIM bins (logbook). B and C are 14 July. SETUP.md says the arms were not recorded. (arms, bins, cables)
- 16 July about 19:00 to 17 July 11:59: 20 mm lead filter in the beam. It is outside the model but changes the beam. Not in the epochs. (lead)
- 10 July MArEx, 15 July helium and 4 August agree with the logbook. The run report has helium on 14 July.

## Uncertain, or not checked

- Lid of the vessel: aluminium or steel. Lower pipe: photos look like steel, n_TOF's update says aluminium flanges.
- The liquid volume per cell is 7.5 L (logbook), 6.5 L (run report, used) or 4 L (procedure).
- Not checked: the 45 x 90 base profile, the crane beam, cable-tray mass per metre, the dump dimensions in detail, hall-wall composition. No particle transport was run: the
  ranking is by material and position.

## Questions for Dylan

1. What is the hexagonal body on the capillary, and is it hollow?
2. What is the small square object in the window ring in all photos of 22 July? It is in the beam and not in the model.
3. Is the lower pipe steel or aluminium?
4. How much liquid went into each cell?
5. What is the rusty block on the lift behind arm C?
