# What lxplus / EOS / AFS / CVMFS hold about the EAR2 room

Searched read-only on 2026-12-26. Local copies: `/home/dylan/x17/ntof_photos/lxplus_docs/` (below: `docs/`).
EOS root: `/eos/experiment/ntof` (below: `$N`).

**Main result.** There is no drawing, photo set or talk on lxplus that documents the 2026 extra shielding. Three things are
useful: a second copy of the full FLUKA hall geometry with its revision history, the Phase-4 collimator tables, and
136 campaign photos that were not in our local photo folder. One of those shows the shielding pile at the beam exit
before the detectors were mounted.

## 1. Finds

### 1.1 Pre-installation photos of the beam exit (most useful for the shielding)
- **Path:** `$N/data/x17/july_beam/pictures/n_TOF X17 July 26-1-001.zip` (765 MB, 232 files, uploaded 2026-08-12, Dylan's album).
  The local `2026-12-26_zip/` holds 96 of the 232. The other 136 are now in `docs/eos_zip_extra/`. I looked at all 136 as
  thumbnails: about 100 are gas gauges, screens and electronics.
- **`PXL_20260629_153439078.jpg`** (17:34 local). View to the south. The wall carries a "south" sign. The door is at the east
  end of that wall. The vacuum chamber stands in the middle of the profile frame, the electronics rack is south of it, and the
  shielding pile lies on the floor around the foot of the chamber.
- **`PXL_20260629_154854544.jpg`** (17:48 local). Close view, from above, of the pile between the beam exit and the rack:
  - green boards with white specks, several, in at least two layers. They look like borated polyethylene (inference from colour only);
  - large flat slabs wrapped in brown plastic. The taped one is about 290 x 260 mm (±15 %). The one on the left is larger, at least 380 mm.
    The material is hidden;
  - flat plates in clear film, grey, one with the CERN label CR-169409. They look like lead (inference);
  - bricks in pink film with brown tape, one with a radioactive-material label. The length is about 210 mm, consistent with a
    standard 200 mm lead brick (inference);
  - narrow grey-wrapped bars, and one painted dark green block;
  - **three loose grey rings**, marked "45", "No 9" and similar. Outer/bore diameter ratio 3.7. If "45" is the bore in mm, the outer
    diameter is about 165 mm. This matches the lead collar of radius 80 mm in the FLUKA pipe (section 1.2), so they are
    probably spare rings of that collar (inference);
  - behind the pile, the edge of the round floor recess and its segmented grey blocks are visible, so part of the recess was not
    covered on that side.
  - The scale of this list is the "45" bore. The pink brick is the independent check (210 against 200 mm).
- **`PXL_20260630_095630923.jpg`, `PXL_20260630_100936126.MP.jpg`** (whiteboard, 30 June): plan with N at the top, D north, A east,
  B south, C west, DAQ rack south of B. Distances written between opposite chambers: 40.8 cm and 40.9 cm. Corner offsets: 3.46 (C–D),
  3.1 (D–A), 3.27 (A–B), 3.15 cm (B–C). What surfaces they refer to is not written.
- **`PXL_20260717_164624282.jpg`, `PXL_20260717_164630425.jpg`** (notebook, 17 July): "Liquid centering" (frame width 60 cm, SiPM wall 62 cm;
  a/b = A 8.1/7.5, B 6.1/8.8, C 5.7/9.3, D 8.3/6.9 cm; d = 1.7, 1.7, 1.6, 1.6 cm) and "Distance from SiPMs back to plastics"
  (b = 3.5 cm for A, C, D; c = A 6.3, B 6.1, C 6.1, D 6.5 cm; f = A 12.3, B 12.7, C 12.7, D 12.3 cm; for A, f is noted "front edge
  of carbon"). The A value of c and some digits are my reading of handwriting: check against the picture before use.

### 1.2 FLUKA geometry of the whole facility, including the hall
- **Paths:** `$N/simul/no_mod_EAR2/ntof.inp` (2022-02-11, owner jpavonro; copy in `docs/no_mod_EAR2/`), `$N/simul/simulation/ntof.inp`
  (2022-07-27, same hall; the part of the diff I read, its first 60 lines, is all near the target), `.../Target3RG_Final.inp` (2021), and MCNP conversions
  `$N/simul/no_mod_EAR2/mcnp/ntof.mcnp`, `$N/simul/simulation/mcnp/ntof.mcnp` (Feb 2022, not opened).
- It is the parent of the `bkg_EAR2` input. The planes I compared with `parts/fluka.json` (floor, walls, pipes, collar, dump) are the
  same, so **I do not repeat them in `parts/lxplus.json`**. This is therefore not an independent confirmation.
- The header (lines 1–60) records the **29/08/2017 revision by F. Ogallar**, "after consulting the appropriate technical drawings":
  bunker rotated by 38.16° ("don't trust it 100 %"), dump materials changed, beam line inside the bunker corrected, cable holes added.
  Line 2496 quotes drawing **tofear2_0099-vAA** for the 78 cm of concrete under the dump. That drawing is not on lxplus.
- Two warnings written in the input: the central block of the dump "seems to be concrete according to the Tech. Draw., but we think
  that it's wrong, so we keep the Iron" (line 5481), and the dump steel is a guess ("Steel, but what type?", region `DumpSt`).
- Orientation check: in the bunker's own axes the door is on the +z wall near the +x end. The 29 June photo shows the door at the
  east end of the south wall. With y up, the only consistent choice is local +z = south, local +x = east.

### 1.3 Collimator tables of the transport code
- **Paths:** `$N/simul/transport_GUI/input/` (Phase 4 files, 2025-01-21), `$N/simul/dev_transport_GUI/input/` (2023) and
  `.../Michi_inputs/` (M. Bacak, 2021–22). Copy: `docs/transport_inp/` (2023 set; the 2025 values are quoted here).
- Phase 4 capture, L from the target centre (m) : aperture radius (mm) = 7.582:100, 8.582:100, 15.132:35, 17.032:18.4, 17.632:13.4,
  17.832:12.6, 17.932:11.7, 18.032:10.9, 18.132:10.9. Phase 4 fission: 15.132:48.25, 18.132:30.
- The 2023 files give the same numbers minus 0.339 m, measured from the EAR2 vacuum window near the target.
- The Phase 3 capture file quotes: technical drawings (F. Ogallar, Sept 2017) exit of the 2nd collimator 18.34 m, of the 1st 8.60 m;
  2017 alignment campaign (M. Diakaki) **floor 18.223 m**, exit of the 2nd collimator 18.023 m, of the 1st 8.54 m;
  offset of the 1st collimator from the 2nd −14 mm, −11 mm. The Phase 4 files carry no offset.

### 1.4 Drawings of the spallation target (not the hall)
- `$N/simul/{no_mod_EAR2,simulation}/drawings/` (copy `docs/no_mod_EAR2/drawings/`): CATIA STEP `TOFLCT__0001.stp` (2015-10-28, part names
  of the target and its vessel), `toflct__0002/0005/0018/0030` plots, a DXF, FLUKA cuts. All concern the lead target and its pit.
- `tofear2_0002bot.png`: section of the EAR2 tube just above the target. Vacuum chamber Ø 320 inner, Ø 330 outer; Ø 400 "concrete tap";
  Ø 80 collimator; EAR2 axis 100 mm from the EAR1 beam axis. Useful only for the bottom of the beam line.

### 1.5 Our own CAD area, `$N/data/x17/cad/`
- `ntof_apparatus/X17 x4 22 07 25_2025-10-21.step` (671 MB, not copied): product list read. Four chambers, SiPM walls, carbon supports and
  brackets. **No room, floor, shielding or beam pipe in it.**
- `quotes/OC26-0450_newingenia_bosch30x30_LS_holders_2026-06-22.pdf`: Bosch 30 x 30 profile for the liquid holders: 8 x 800, 16 x 600,
  16 x 200, 2 x 2000 mm (42 pieces, 23.2 m, for all arms and spares). `quotes/5127_apra_crate_parts_2026-03-27.pdf`: crate, 2.5 mm aluminium.
- `sim_geometry_2026-06/current_geometry.pdf` (2026-06-18): layout of the simulation then. Superseded.

### 1.6 Others
- `$N/data/x17/ntof_x17_nov_25/nTOF-X17-Nov-BeamTest-Logbook.pdf` (Dec 2025, 19 pages): early December access, chambers moved from about 20 cm to
  about 5 cm from the beam pipe. Nothing on shielding.
- `$N/DAQ/2026/EAR2/` lists `Capture_BKCG_test_2` (runs from 223833, 20–29 May 2026) and `$N/DAQ/2025/EAR2/Capture_Background_Test`
  (runs from 221919, Oct 2025). They are raw data only, but they date the background tests by the capture group.
- Already in our repo, but relevant here: `ntof_july_analysis/leadshield_compare/README.md` records that **"a large amount of shielding lead was
  removed" on the morning of 2026-08-04** (run_132 stopped at 08:44 for it). The model needs a before and an after. Where the lead stood
  and how thick it was is not recorded there. The local photos `PXL_20260804_0709*.jpg` (09:09 local) are from that morning; I did not study them.

## 2. Numbers for the model

y = (L − 19.5 m), as in SCHEMA.md. FLUKA heights are from the target centre.

| quantity | value | source |
|---|---|---|
| hall floor | L = 18.40 m, y = −1100 mm | ntof.inp `box2` |
| hall floor, **conflict** | L = 18.223 m, y = −1277 mm | 2017 alignment, quoted in ear2_Phase3_Capture.inp |
| exit of the 2nd collimator, **conflict** | 18.183 m (ntof.inp), 18.34 (2017 drawings), 18.023 (2017 survey), 18.132 (Phase 4) | as listed |
| hall inside, east–west x north–south x height | 6.80 x 5.84 x 5.50 m | ntof.inp `box2` |
| beam axis to walls inside | south 3.65, north 2.19, east 4.28, west 2.52 m | `box2`; compass from the photo |
| round recess in the floor | r 500 mm, 217 mm deep | `EA2ZEX3`, planes 1818.27 and 1840 |
| lead ring in the recess | r 176–385 mm, 40 mm thick | `EA2SH1` |
| Li-polyethylene disc on it | r 490 mm, 230 mm thick, top 63 mm above the floor | `body6`, `REG2` |
| lead collar inside the lower pipe | r 80 mm, L 18.499–19.199 m, y −1001 to −301 mm, conical bore | `REG1` |
| lower pipe, Al | r 92–97 mm up to L 19.21 m, then r 51–56 up to 19.23 m | `E2TUBE24` |
| vacuum windows | Al, 0.1 mm, at y = −267 and y = +1260 mm | `Al100`, `Al200` |
| upper pipe, Al | r 92–97 mm from L 20.92 m, then r 158.5–165 mm from 22.12 m | `E2TUBE27`, `E2TUBE28` |
| ceiling under the dump | 780 mm, L 23.90–24.68 m | `borconc`, drawing tofear2_0099-vAA |
| dump, from inside | B-PE 0.40 m cube, steel to 0.80 m, iron to 1.60 m, concrete to 3.20 x 3.20 x 2.40 m | `Dump5/6/1/3` |
| loose rings on the pile, 29 June | Ø ~160/45 mm, ~70 mm high (±20) | photo, section 1.1 |

- The floor conflict is **177 mm** and it is larger than any detector tolerance. For the model, what matters is the height of the
  station above the floor. This should come from our own measurement or photos, not from L − 19.5 m.
- The FLUKA is a 2017 state. It has none of the loose shielding, supports, crane, valves or cable trays.

`parts/lxplus.json` holds only the three loose rings. I did not add the slabs and bricks: their material, thickness and
position cannot be read well enough from one picture.

## 3. Looked for and not found
- Any plan, study or photo of the **2024–2026 extra shielding** at the EAR2 beam exit.
- Hall floor plans or civil drawings (`tofear2_0099-vAA` and its series), CAD of the hall, GDML or Geant4 geometry of the hall.
  The Geant4 code in `$N/RunAnalysis/Geant4` is a LaBr3/HPGe set-up; I read only its file list.
- Geometries of the TAC, sTED, DDX, i-TED, SIMON, PPAC groups; talks about EAR2 (the `.ppt` files under `simul/pceet075-www` are from
  2003–2007, before EAR2; that list was cut at about 40 names, and a name search for EAR2 found nothing).
- Crane, support columns, valves, cable trays: nothing outside our own photos.
- **No access** (not attempted further): `/eos/project/n/{ntof,ntof-exp,ntof-facility,ntof-nd146,ntofci}` and
  `$N/repositories/pictures/{pictures_EAR,pictures_Eric,pictures_28july2009}`. The facility project area is the most likely home of the
  drawings. The hall layout and shielding would have to be requested from the n_TOF technical team.
- Empty: `$N/user/{a,b,m}`, `$N/www/ntofweb`, `$N/data/MArEX`. `/afs/cern.ch/exp/ntof` and `project/ntof` no longer exist. No n_TOF
  repository in the CVMFS listing (`/cvmfs` shows only mounted repositories).
- Limits of the search: names and extensions only, to a depth of 4–7. The listing of `$N/simul` returned an error code (rc 7), so
  it may be incomplete.
