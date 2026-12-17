# Resistive strips: what to rewrite once Stephan confirms the dimensions

Written 2026-12-15, to be applied once Stephan answers. **Dylan locked the numbers on 2026-12-16, without waiting for
Stephan, and the rewrite is applied (next section).** The rest of this page is kept as the record of the plan.

## Locked and applied 2026-12-16

The resistive strips of chambers A–E are **486 µm wide, with 294 µm gaps, on the 780 µm pad pitch** (Dylan,
2026-12-16: "lock in the new resistive strip pitch and width"). **The gaps lie over the pad centres**: that is measured
on the microscope photos and was carried along by the session; Dylan's lock-in names only the pitch and the width
(`DECISIONS_LEDGER_2026-12-17.md` §2). The coverage is 486/780 = 0.623, about 528 strips over the 412 mm print. There is no 31.2 mm strip/pad
beat. Only the provenance of the June screen stays open, for the record (Stephan question 9).

Changed:

- **Detector description:** `spec.py`, the spec page, `CONSTRUCTION_DOSSIER.md`, `REWORK_PLAN_2026-12-16.md`,
  `microscope_2026-12-15/FINDINGS.md`, `CHANGES_2026-12-14.md`, `docs/PARAMETERS.md`, `RECONSTRUCTION_BASIS.md`, the
  project `CLAUDE.md` and `HANDOFF.md`.
- **Papers:** v5 `02_chambers.tex` and the technical report (`T2`, `T6`), pushed to Overleaf. v2 (`03_design`, `A6`),
  v3 and v4 (`02_chambers`) in the repo only, because those projects are frozen or not linked. The MPGD26 proceedings
  in the repo only. Paper I v1 (`papers/paper1/`) is frozen and still says 550 on 800 µm.
- **Simulation (MX17_Geant `3cb5bb8`):** the Geant4 geometry (527 strips, gaps over the pad centres), the response
  constants (`N_ESL_PER_SUPER` 40 in the same 31.2 mm box), the solver checks, the geometry dump, the model figures and
  the docs. No sample and no kernel has been produced with them.
- **Analysis:** `ntof_processing/mm_flash` (board accounting), `rerun/model_audit/followups/fc_sigma0_trade`
  (σ box 0.16 → 0.14 mm), `sps_beam_test_26/analysis/cloud_basics` (decks, snap test reopened),
  `papers/paper2/hits_daq/coupling` (imaging route reopened), `mpgd26` scene constants (talk images not rebuilt).
- **Site notes:** the 3D readout stack, the two detector-model decks, the microscope photos, the beam attachment, the
  response chain and response-sim state, the γ-flash note, the Paper I figures caption, and a "reopened" banner on the
  det3 X-asymmetry note.

What has to be redone because of the change: the report of the session of 2026-12-16 and the `HANDOFF.md` list.

## Status 2026-12-16: his answer covers the winter boards, not the June ones

Read `microscope_2026-12-15/FINDINGS.md` §10 first. The January to May print is the M-Cube screen (683 µm, MultiGen v4).
Chambers A, B and E show no 683 µm beat in their own cosmic data, so point 2 below is measured for them. Still to
confirm: that a new 486-on-780 screen was used on 8–10 June.

**The X-asymmetry study needs the same correction** (MX17_Geant `scratchpad/2026-10-21/FOLLOWUP.md` §15). It concluded that the
simulation overstates the imprint of the strips 5–10 times, because no beat is seen in June. With a 780 µm print no beat is
expected. The May board does show its beat, with an amplitude of 0.089 against 0.127 simulated for 550 on 800 µm.

**Done on 2026-12-16, on Dylan's go-ahead and before Stephan's confirmation:** Paper I v5 and the technical report (text and
tables), the material model, and the drawings (Fig. 3(b) and (c) and `chamber_stack`: 486 on 780 µm, gaps over the pad
centres; Fig. 3 captions of v2 to v5). The text and tables of v2, v3 and v4 still say 100 on 488 µm. The simulation, the
other texts and the published notes below are not done. If Stephan gives other numbers, change `RS_WIDTH` and `RS_PITCH` in the three scripts.

## What Stephan has to confirm

1. The resistive strips of the five chambers are **486 ± 5 µm wide on a 780 ± 3 µm pitch** (the
   pitch is the pad pitch).
2. All five chambers A–E carry this June print, and not the 680 µm print of January to May.
3. The gaps lie over the pad centres by design, so the strips are aligned to the pads over the whole board.
4. Which pattern the transparency of October was (next section).

Evidence: `microscope_2026-12-15/FINDINGS.md` §3, and https://dylan-neff.web.cern.ch/notes/mx17-microscope-photos.html
(slides 3 and 4). Eleven June photos show the strips, six give a pitch, and they come from two boards only.

**If he gives other numbers,** do not apply this page. Compare his numbers with the photos first.

## One measurement disagrees: the print film of October

On 2026-10-22 Dylan photographed the strip pattern on a transparency with a phone and a steel ruler. The pitch was
760.7 µm ± 1 % and the dark part was 528 µm wide (`MX17_Geant/scratchpad/2026-10-21/FOLLOWUP.md` §14). It was taken as
the production pattern, and Stephan never confirmed it.

The microscope photos of the June boards exclude 761 µm. The ratio of strip pitch to pad pitch is 0.997 ± 0.004, and
761 µm would give 0.975. The pads would also move by 19 µm from one gap to the next, which the photos do not show.
The film may be another version of the pattern, or the scale of the phone photos may be 2.5 % wrong. We do not know
which.

**Reopened and answered on 2026-12-16: `rerun/paper1_gap/xasym_registration/README.md`.**

**This touches a closed study.** The chamber-A X-asymmetry study was closed on 2026-10-23 with the strips excluded as the
cause, because 761 µm strips cannot stay aligned with 780 µm pads. The study itself says that only a print locked to the
pads (780 µm) could produce an asymmetry over the whole board (FOLLOWUP §15 B). It also found that the beat expected for
761 or 800 µm strips is absent from the data of chambers A and B. A 780 µm print has no beat, so this absence agrees with
the new pitch. The exclusion of the strips therefore has to be looked at again. This does not show that the strips are
the cause.

## Rewrite list

Numbers to use: width 486 µm, gap 294 µm, pitch 780 µm, coverage 0.623, about 528 strips over the 412 mm print, gaps over
the pad centres.

### Paper I (run `papers/overleaf.sh status paper1` and `paper1_v2`, then `pull`, first; Stephan edits it too)

| file | now |
|---|---|
| `papers/paper1_v2/sections/03_design.tex:132-135` | 100 on 488 µm and the story of the TomoMu screen; `\askStephan` |
| `papers/paper1_v2/sections/03_design.tex:160` | "Panels (b) and (c) still draw ... 550 on 800" |
| `papers/paper1_v2/sections/A6_moved.tex:73,84` | the "800 µm strip/pad beat" |
| `papers/paper1_v3`, `_v4` `sections/02_chambers.tex:123,145`; `_v5` `:107,129` | same table row and caption sentence |
| `papers/paper1_techreport/sections/T2_design_production.tex:39-42,67`, `T6_parked.tex:74,85` | same as v2 |
| `papers/paper1/sections/02_design.tex:50`, `08_tracking.tex:39` | the question to Stephan, the beat (v1, only if it is still used) |
| `papers/paper1_v2/figs/make_chamber_stack.py:159` | done 2026-12-16 (was 0.550, 0.800, arbitrary phase) |
| `papers/paper1_v2/figs/make_readout_layout_cd.py` | done 2026-12-16 (was 0.800) |
| `papers/paper1_v2/figs/make_readout_stack_3d.py`, `figs/render3d/` | done 2026-12-16; the published 3D note itself is not |
| `papers/paper1_v2/figs/make_material_stack.py:21,91` | coverage 100/488 → 486/780; regenerate the table, JSON and `material_table.tex` |
| `papers/PAPER1_BOARD_MESH_TODO_2026-12-14.md` | the "Waits for an answer" item |

The sentence that the design came from the TomoMu screen (100 on 488 µm) has to be checked with Stephan too. Also ask about
"delivered in November 2025", since bare boards were photographed on 4 September 2025.

### Other text

- `papers/mpgd26_proceedings/main.tex:76`: "0.80 mm pitch".
- `RECONSTRUCTION_BASIS.md:25`: "the 550 µm ..." in the footprint description.
- `rerun/model_audit/followups/fc_sigma0_trade/stackup_induction.py:5`, `sps_beam_test_26/analysis/cloud_basics/make_basics_deck.py:103`
  and `make_model_deck.py:344`: 550 on 800.
- `mpgd26/` (`scenes_chamber.py`, `make_share.py`, `slides/`): the talk as given. Do not rewrite it, only correct it if reused.
- `docs/detector_spec/` (`spec.py`, dossier, spec page) already carries the new numbers. Remove "to be confirmed".

### Simulation (`~/CLionProjects/MX17_Geant`)

- `shared/MX17ModuleGeometry.hh:102-103,259`: strip width, pitch and `pasteCoverage = 550/800`; the strip phase.
- `response/common/constants.py:29-41` and `:164-168`: ESL values and the beat period (there is no beat at 780 µm).
- `README.md:39,75,149`, `design/NEEDED_INPUTS.md` §6c, `design/RESPONSE_SIM_PLAN.md:664`.
- Response kernels: rebuild for 486/780. The box is then a single pitch instead of 31.2 mm. Estimate the run time first.
- `scratchpad/2026-10-21/FOLLOWUP.md` §14–15: revisit the exclusion of the strips in the X-asymmetry study.
- Add the change to `docs/detector_spec/CHANGES_2026-12-14.md`, which says which simulation has which chamber.

### Published notes that show the old strips

`mx17-readout-stack-3d`, `mx17-detector-model-slides`, `mx17-basics-oct19`, `mx17-paper1-figures`, `det3-x-asymmetry` on
dylan-neff.web.cern.ch/notes (found by a text search, each still to be opened). Fix the 3D note first, since Fig. 3(c) comes from it.
