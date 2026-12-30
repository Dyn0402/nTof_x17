# ear2_room: the n_TOF EAR2 room with the MX17 set-up in 3D

A model of the hall, the beam line, the shielding and our set-up from 29 June to 10 August 2026. Its purpose is the
material around the detectors, for the background analysis. Started 2026-12-26 from Dylan's photos, n_TOF's FLUKA
geometry, our CAD and Geant4 geometry, the collaboration-meeting slides and the literature.

```bash
../.venv/bin/python build.py              # parts/*.json + edits.json -> out/ear2_room.html (with photos: keep it local)
../.venv/bin/python build.py --no-photos --out out/ear2_room_public.html
./shot.sh "view=Outside" /tmp/a.png       # headless screenshot; ?view= ?photo= ?day= ?color= ?map=1
```

Published without the photos at <https://dylan-neff.web.cern.ch/notes/ear2-room-3d.html>, linked from the X17 board. To update it, build with
`--no-photos --out <tmp>/ear2-room-3d.html`, then `dylan-cern-site/scripts/add-note.py <file> --slug ear2-room-3d --force --deploy`
(repeat `--title`, `--summary` and `--tags`).

| file | what |
|---|---|
| `SCHEMA.md` | the frame, the part format, the evidence rules. Read it first |
| `parts/*.json` | the parts by source, each written by the `build_*.py` next to it (`web`, `lxplus` and `shielding_talks` are cross-checks, not drawn) |
| `edits.json` | **corrections go here**: `set` (by id), `set_prefix`, `drop`, `add`, the dated `epochs`, the floor height |
| `changes/*.json` | the corrections of the reviews of 26 and 27 December (`r2_*`, and `r3_photos_may.json` from the photos of February to May 2026), one layer per topic, applied before `edits.json` in the order given there (`changes`) |
| `check_model.py` | overlaps, things without support, dates, masses, arm against arm. `--day 2026-07-20`, `--all`, `--self-test`. Run it after every change |
| `photo.py` | the parts drawn as wires over a photo (`overlay`), camera position from clicked points (`solve`), a point from two photos (`tri`) |
| `materials.py` | density, radiation length and colour of each material |
| `template.html`, `build.py` | the viewer and its build; `build.py` also writes `out/parts_all.json` with volume and mass per part |
| `research/*.md` | what each source says, with contradictions and open questions. `research/review_2026-12-26/README.md` is the summary of the review |

The viewer needs three.js from the `dylan-cern-site` checkout. The photos are in `~/x17/ntof_photos/` on the laptop. The slides in
`~/x17/ntof_photos/indico/` are internal to n_TOF: do not publish them.

## The rear sheets of the SiPM walls are out (2026-12-28)

The 2 mm aluminium sheets behind the bars were removed before July (`../docs/SIPM_WALL_ALUMINIUM.md`), so `edits.json` drops `wall_al_6_A`, `wall_al_6_B`,
`wall_al_6_C` and `wall_al_7_D`. `check_model.py` now reports one missing carrier for the bars and their SiPM boards. This is expected: the plastic
spacers and the foils that hold the bars are not in the model. The check needs `shapely` (`~/.venvs/user-tools/bin/python`). The public page was rebuilt on 28 December.

**2026-12-30:** the capsule is drawn at x −12.2, z −5.7 mm (`parts/build_setup.py`). With the corrected beam axes it is at about x −15, z −10 mm (`../rerun/ntof/holistic7`). Not redrawn.

## Round 3 (2026-12-27): 25 photos of November 2025 to May 2026

- Two white "drums" in the north-east corner are solid stacks of white discs, 145 kg each (diameter 630 +- 40 mm, height
  500 +- 30 mm). Polyethylene is inferred from the look. Boron or lithium content is unknown.
- The cylinder under the yellow blankets is 490 +- 30 mm in diameter. Its material is NOT known: 260 kg if polyethylene, about
  2200 kg if steel (length of 1.5 m assumed).
- The slot in the Li-PE disc is 210 mm wide, not 70 mm. The middle cable tray is almost empty.
- The lead inside the lower pipe stays unproven: no photo shows the inside of the pipe.
- The B4C target of 14-15 July: disc 60.5 +- 1.5 mm x 2.40 +- 0.15 mm on a woven carbon plate of 0.95 +- 0.20 mm, about 82 x 82 mm
  with an opening of 65 mm. The 64 mm of round 2 is superseded.

## Decisions made in the merge (2026-12-26)

- **Heights.** The photos put the chamber centre 1.51 m (+-0.03, `PHOTOS_FLOOR.md`) or 1.55 m (+-0.05, `PHOTOS_ROOM.md`) above the floor.
  The model uses 1.51 m and shifts the whole FLUKA hall to it (`L_STATION` in `parts/build_fluka.py`). With the published floor levels
  (18.16, 18.22, 18.40 m) the chamber centre would then be 19.67 to 19.91 m from the target, not 19.5 m. **Closed 2026-12-28:** 19.685 m, floor at 18.17 +- 0.04 m
  (`rerun/ntof/holistic3/roles/flight/`).
  If 19.5 m is a length fitted to the time of flight, both can be right to about 0.1 m (an inference, see `research/review_2026-12-26/`).
- **Ceiling.** 5.50 m above the floor (literature). The review measured 5.50 to 5.55 m in the photos and excludes the earlier 5.9 m.
- **West and east walls** from the 2013 plan, which the photos confirm in the west. **The pipe above the floor** from the photos, not from FLUKA.
- **Lead (Dylan, 26 Dec 2026).** The brown-wrapped plates were lead. The dark rings are definitely lead (he checked the close-up photos). He does not remember which four slabs left on
  4 August, but expects a roughly symmetric choice. The model takes out one bare slab on each side (`pf_pb_a` to `pf_pb_d`).
- **Unknown to Dylan:** the cylinder under yellow mats, the white drums, which collimator we had, and whether the height above the floor was ever taped.
- **Public repo.** Dylan agreed to commit this folder. The photos, the slides and the built page (which contains photos) stay out of it.

## The review (26 and 27 December 2026)

The model was checked for physical sense and against 50 photos with a known camera position. It grew from 640 to 1517 parts, and to 1736 after a second round on 27 December
(helium line, expansion bottles, mesh boxes, B4C target: `research/round2_2026-12-27/README.md`). The main corrections and what is still
wrong are in `research/review_2026-12-26/README.md`. The confidence level of every part is shown in the viewer: 425 of the 1736 parts are guesses.
