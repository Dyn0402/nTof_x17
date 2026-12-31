# MPGD2026 proceedings (JINST)

Dylan Neff, "Large-area Micromegas as compact TPCs for the X17 search at n_TOF" (title chosen by Dylan, 31 Dec 2026),
oral talk, MPGD2026, Prague, 3 Sept 2026. **Deadline: 17 January 2027**, submitted via jinst.sissa.it
(Submit → "submit a proceedings contribution" → MPGD2026).

- Limit: **5 pages** for an oral talk, not counting authors/affiliations, acknowledgements or references.
  The current draft's body runs over pages 2–6.
- `main.tex` follows the official JINST template; `jinstpub.sty` is SISSA's own copy (same as the Overleaf template).
- `figures/*.pdf` are the figures of the second draft, made by `figs/make_figures.py` (see below). The PNG/JPG files are
  from the first draft and `main.tex` no longer uses them. `share_kernels.png` and `share_decompose.png` are still read
  by `papers/paper2/collect_figures.py`, so don't delete those two.
- `\askDylan{…}` (cyan) and `% TODO Dylan` mark open items. Remove all of them before submitting.
- `draft_preview.pdf` (gitignored, local only) is the last local build, with the real newtx fonts:
  `pdflatex main.tex` three times (no bibtex).

## Second draft (2026-12-22)

Follows Dylan's hub note `MPGD26_Proceedings_Notes`: a summary of Paper I with the figures of the talk. The performance
numbers are **the state of the talk** on purpose (efficiency 93.1 %, σ68 1.19°/1.23°), not the later ones of Paper I.
The text only says that the calibration has since been improved.

    cd mpgd26 && ../.venv/bin/python make_chamber.py --no-slide     # once: the chamber render (gitignored)
    .venv/bin/python papers/mpgd26_proceedings/figs/make_figures.py

| Figure | Slide | How it is made |
|---|---|---|
| `setup` | 15.10, 15.1 | plan drawing re-run; capsule render from the deck, relabeled |
| `chamber` | 7, 8 | render re-run with the current geometry (486/780 µm strips); µTPC pictures from the deck |
| `forward_fit` | 11 | pixels of the deck picture, new axes |
| `performance` | 13, 14 | map: pixels of the deck picture. Resolution: `mpgd26/data/angle_resolution.json` |
| `flash_recovery` | replaces 20 and 21.6 | run_57 HV scan, `figs/data/metrics_run_57_perdet.csv` (EOS `july_beam/analysis/flash_recovery/run57/`) |
| `imaging` | 23.2, 24 | counts read back from the deck picture; fans: pixels |

The August tables behind the map and the imaging were not found, hence the read-back. On slide 23.2 a bin with one track
had the background color, so those tracks cannot be recovered (7,048 of 8,282 are drawn; the caption says so).

What differs from the slides or the first draft, and why:
- Slide 21.6 is not used. Its X17 curve takes IPC/capture = 2.1e-3 below 2 eV, which is not valid there
  (`mpgd26/make_x17_rate_thermal_corrected.py` lowers the thermal bins by ×61 and ×25). No X17 rate is quoted.
- No "~1° physics floor" band on the resolution plot: Paper I now measures 0.7–0.8°.
- The charge-sharing figures and "late copies" text are gone: they describe the retired copy kernel.
- DREAM samples every 60 ns; the first draft said 20 ns.
- L = 235 mm in the imaging figure is the distance of the talk; pass 2 uses 239.6 / 239.1 mm.
- Decided by Dylan, 2026-12-22: keep the state of the talk throughout (L = 235 mm, resolution 1.19°/1.23°, no improved
  numbers), and the author list of the conference listing. Dylan has two affiliations, Manchester and INFN LNL (to be
  confirmed). No "on behalf of the n_TOF Collaboration", as in the talk.
- The pillars are not mentioned (`papers/PUBLICATION_BLOCK.md`).

Overleaf project (Dylan's copy of the JINST template): https://www.overleaf.com/project/6ad72207b122b98dea142d04 ,
linked 2026-10-20 with `papers/overleaf.sh` (remote `overleaf-mpgd26_proceedings`). Day to day:

    papers/overleaf.sh pull mpgd26_proceedings   # bring Overleaf edits in (commit your own first)
    papers/overleaf.sh push mpgd26_proceedings   # send repo commits to Overleaf

The template's own files (main.tex, biblio.bib) were replaced at the project's head and stay in its history;
its jinstpub.sty, JHEP.bst and line numbers were adopted. Set `main.tex` as the main document in Overleaf if it isn't.
