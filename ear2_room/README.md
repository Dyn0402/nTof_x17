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
| `materials.py` | density, radiation length and colour of each material |
| `template.html`, `build.py` | the viewer and its build; `build.py` also writes `out/parts_all.json` with volume and mass per part |
| `research/*.md` | what each source says, with contradictions and open questions |

The viewer needs three.js from the `dylan-cern-site` checkout. The photos are in `~/x17/ntof_photos/` on the laptop. The slides in
`~/x17/ntof_photos/indico/` are internal to n_TOF: do not publish them.

## Decisions made in the merge (2026-12-26)

- **Heights.** The photos put the chamber centre 1.51 m (+-0.03, `PHOTOS_FLOOR.md`) or 1.55 m (+-0.05, `PHOTOS_ROOM.md`) above the floor.
  The model uses 1.51 m and shifts the whole FLUKA hall to it (`L_STATION` in `parts/build_fluka.py`). With the published floor levels
  (18.16, 18.22, 18.40 m) the chamber centre would then be 19.67 to 19.91 m from the target, not 19.5 m. Open.
- **Ceiling.** 5.50 m above the floor (literature). The photos prefer 5.9 +- 0.15 m. Open.
- **West and east walls** from the 2013 plan, which the photos confirm in the west. **The pipe above the floor** from the photos, not from FLUKA.
- **Lead (Dylan, 26 Dec 2026).** The brown-wrapped plates were lead. The dark rings are definitely lead (he checked the close-up photos). He does not remember which four slabs left on
  4 August, but expects a roughly symmetric choice. The model takes out one bare slab on each side (`pf_pb_a` to `pf_pb_d`).
- **Unknown to Dylan:** the cylinder under yellow mats, the white drums, which collimator we had, and whether the height above the floor was ever taped.
- **Public repo.** Dylan agreed to commit this folder. The photos, the slides and the built page (which contains photos) stay out of it.
