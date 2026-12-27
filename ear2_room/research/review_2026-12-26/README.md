# Review of the model, 26 and 27 December 2026

Dylan asked for two checks: is the model physically sensible, and does it agree with the photos? Seven agents each took one part of the
room, one wrote the geometry checker, and at the end two fresh agents (`v_room`, `v_setup`) compared the corrected model with the photos.
Each file here is the report of one of them, as handed in. Paths in them point to the working folder on the laptop
(`/media/dylan/data/work/ear2_review/`), which also holds renders next to photos and is not public.

The corrections are in `../../changes/<name>.json`, applied in the order given in `../../edits.json`. A later layer wins over an earlier
one, so a number in an early report can be out of date. `out/parts_all.json` is the result.

## What the review changed

- **Spill trays.** There were three, below A, C and D, and none below B (`0717_090049294`, `0810_091300525`). They are RS PRO 893-0369 trays:
  black polyethylene, 600 x 400 x 155 mm, 20 l, about 3 kg, with a yellow grate of 5 x 9 holes. A and D came on 13 July, C on 15 July (inferred).
- **Frame.** The long beams are single 45 x 45 profiles, not 90 mm high, and the west one was 80 mm out of place.
- **Helium gauge.** It was a solid steel block on the beam axis. It is 60 to 70 mm beside the axis.
- **Detectors.** Liquids and plastics had another arrangement until the evening of 14 July, which now has its own dated parts. PMTs, expansion
  bottles, clamps, flash boxes, SiPM boards and the chamber mesh were corrected or added.
- **B4C target (14 July).** It stood on a rod. The height given here at first (0.26 m below the centre) was wrong: it stood at the height of the capsule, see
  `../round2_2026-12-27/README.md`.
- **Lead of the pile.** 560 +- 120 kg before 4 August and 440 +- 90 kg after, from the visible pieces. The lead stack inside the lower pipe
  (96 kg in the model) is not seen in any photo and is labelled as assumed.
- **Plug above the collimator** is lead (Weiss 2015, INTC-P-587-ADD-2). n_TOF's FLUKA input of 2022 has polyethylene there.
- **Cables and gas lines** (about 40 kg in total) were missing.
- **Hall.** Ceiling at 5.50 to 5.55 m, lighter columns, open ladder trays, and about 100 smaller things.

## State after the merge

1517 parts (1736 after round 2). `check_model.py` finds no overlap that is an error, and the set-up stands as one body on all days. Known remaining problems:

- 31 pieces of the pile rest badly (a gap or a tilt of up to 10 cm under them), so heights in the pile are good to a few cm only.
- The lower rack profile is 34 mm inside a green slab, within the stated errors. 243 pairs of loose cable strands overlap.
  A Geant4 export has to cut or merge these.
- The SE column may stand 30 to 50 mm further east.
- The supports in `final.json`, and seven of the eight corner blocks in `checks.json`, are assumed. Nothing in the photos shows them.
- Cable routes can be off by 100 mm.
