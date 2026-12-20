# MX17 papers: manuscripts

> **Paper I and its technical report are blocked from publication since 2026-12-20 (Dylan).** Work and Overleaf pushes
> continue. Reason and how to lift it: `PUBLICATION_BLOCK.md`.

The two companion papers of `mx_june_cosmic_qa/PAPER_PLAN.md`, as LaTeX, at outline stage.

| dir | paper | Overleaf |
|---|---|---|
| `paper1/` | I. Detector & performance, the first version (cosmic bench + det4 at SPS). Frozen since 2026-11-23: its text is superseded by `paper1_v2/`, and it stays only because v2 still uses its figures and producers | its Overleaf project "MX17 Paper I" (`https://git.overleaf.com/6ad61186fe591228d14dac68`, shared with Stephan) now carries the `paper1_v2/` text: `overleaf.sh … paper1` syncs `papers/paper1_v2/` (third column of `overleaf_remotes.txt`) |
| `mpgd26_proceedings/` | MPGD2026 proceedings (JINST, 5 pages, due 2027-01-17) | linked 2026-10-20 (`https://git.overleaf.com/6ad72207b122b98dea142d04`) |
| `infn_in2p3_2026_abstract/` | abstract draft, INFN–IN2P3 detector R&D conference (Frascati, Dec 2026), not submitted | — |
| `paper1_v2/` | Paper I reorganised (2026-11-10): the same content ordered along the measurement (gas and calibration, angle, efficiency, two particles, chamber as built), two new sections (why the angle; what a straight track misses), rebuilt figures. On 2026-11-23 the v2 text was copied into the shared v1 Overleaf project, so both projects hold the same paper. New figure scripts in `paper1_v2/figs/`, numbers run down in `paper1_v2/NUMBERS_RUNDOWN.md` | "MX17 Paper I" (the `paper1` row; its own v2 project was retired 2026-11-25) |
| `paper1_audit/` | audit of Paper I (2026-11-10): organisation, key figures, numbers that disagree, plots to add. Open `report.html`; `make_report.py` builds it (and its untracked `thumbs/`) | not synced |
| `paper2/` | II. Reconstruction: the waveform forward model, its calibration, the fleet, one H0 / H2c / W table (NIM A). First prose draft 2026-11-18 (14 pages with notes); new figure scripts in `paper2/figs/` | linked 2026-11-18, "MX17 Paper II (reconstruction)" (`https://git.overleaf.com/6afd95721cafc7642db6e620`), not shared |
| `tpc_mixing_review/` | III . The single-time bias: C/N^2 + b measured and decomposed, remedies, what a hit readout must record, literature survey (JINST, a few weeks after I + II) | linked 2026-11-18, "MX17 Paper III (single-time bias)" (`https://git.overleaf.com/6afd959240ffa63d38038700`), not shared |
| `paper1_v3/` | Paper I reordered (2026-11-30): the v2 text with the performance first (angle, efficiency, two particles), then the gas and the chamber as built, a requirement table in the introduction, and the long appendices moved out. A copy for comparison: `paper1_v2/` stays the version on Overleaf. Map of what moved, build and open points: `paper1_v3/README.md` | not synced |
| `paper1_v4/` | Paper I, the v3 order with the prose reduced (2026-11-30): body 29 pages (v2: 37), three figures and their detail moved to the technical report. Tentative ("put in a v4 for now"). What was cut, moved and rewritten: `paper1_v4/README.md`, `paper1_v4/CUT_CHECK.txt` | not synced |
| `paper1_v5/` | Paper I, v4 with Sections 1 to 3 shortened (2026-12-01): body 28 pages, angular resolution on page 11. The current candidate. The chain v2 → v3 → v4 → v5 and every change: `paper1_v5/README.md` | linked 2026-12-16, "MX17 Paper I v5" (`https://git.overleaf.com/6b228a306d6d1aabea7639b8`), not shared. Self-contained through `papers/standalone.py` (run it before each push) |
| `paper1_techreport/` | Technical report that accompanies Paper I (target: JINST Technical Report, decided 2026-11-30): design and production in detail (Stephan's part, with photographs), discharges and currents, stability and timing, the mesh and cathode surfaces of chamber A. Built from the old appendices A, C, D, F, H of v2; uses the figures and `refs.bib` of `paper1_v2`; cross-references Paper I through `xr` | linked 2026-12-16, "MX17 Paper I Technical Report" (`https://git.overleaf.com/6b228a42d786f42a1c455dd6`), not shared. Self-contained through `papers/standalone.py` |
| `paper_split_decision/` | the decision page that split Paper II into IIa + IIb (renamed Paper II and Paper III on 2026-12-18) and Dylan's answers (`DECISIONS_2026-11-13.md`) | — |

Journals (decided 2026-11-01, split 2026-11-13): Paper I → JINST, II → NIM A, III → JINST; reasoning in `JOURNAL_STRATEGY.md`.

**Names (Dylan, 2026-12-18):** the reconstruction paper (`paper2/`) is **Paper II** and the single-time-bias paper (`tpc_mixing_review/`) is **Paper III**. Documents written before 2026-12-18 call them IIa and IIb. The BibTeX keys stay `paperII` and `paperIIb` (readers see only titles). The Overleaf project titles still say IIa and IIb until renamed in the Overleaf web page.

PAPER_PLAN.md still owns the outline states and the work list. The `.tex` sections carry the same
state in a box at the top of each section; when a state changes, change both.

## Writing style

Paper text is written in Dylan's style: simple, pedagogical, one claim per sentence. Read `WRITING_STYLE.md` before
writing or editing any section. `check_rewrite.py <before> <after>` checks that a prose rewrite kept every number,
reference, label, box and comment.

## Layout of a paper

    main.tex            class, packages, \input of the sections (one file per section, so edits rarely collide)
    sections/NN_*.tex   the text
    figures.toml        the figure manifest: one [fig.<id>] per figure
    figures/<id>.pdf|png  generated by ../make_figures.py -- don't edit by hand
    drafting.sty        outline macros (identical in both papers)
    refs.bib

## Drafting macros

| macro | renders as | use |
|---|---|---|
| `\sectionstate{ready}{backed by …}` | coloured box | PAPER_PLAN state and where the result lives |
| `\intent{…}` | grey italic | what the section must establish; delete when the prose exists |
| `\tbw{…}` | dark grey `[To write: …]` | an outline of prose still to write. Drafted prose is plain text: once a paragraph is written, drop the `\tbw` (2026-11-04: prose wrapped in it rendered grey and made the draft hard to read) |
| `\askStephan{…}`, `\askDylan{…}` | inline orange / cyan box | questions for a person; also listed on page 1 |
| `\analysis{D3}{…}` | inline red box | analysis still to do, with its work-list id |
| `\requote{1.15°}` | purple with RQ | a number that must be re-derived before it is quoted |

`\draftnotesfalse` in `main.tex` hides all of them for a clean read.

## Figures: how to swap one

Every figure is `\includegraphics{<id>}` with no extension, so the `.tex` never changes. The file comes from
`figures.toml`:

    state = "current"      copy `source` as it is
    state = "superseded"   show `source` faded under "SUPERSEDED: DO NOT QUOTE" (hits-based angles, positions, depths)
    state = "placeholder"  grey box with the title, a note and the producer command

To replace one: point `source` at the new file, set `state = "current"`, then

    .venv/bin/python papers/make_figures.py paper1                 # or paper2, or all
    .venv/bin/python papers/make_figures.py paper1 --only gas_vE   # one figure
    .venv/bin/python papers/make_figures.py paper1 --run           # run each `producer` first
    .venv/bin/python papers/make_figures.py all --list             # status table only

Floats are `[tbp]` and `placeins` keeps them inside their section (`main.tex`); use `[tbp]`, not `[t]` or `[h]`, for new ones, or they pile up at the end of the document.

A missing source falls back to a placeholder, so the paper always compiles. The reconstruction-basis rule
applies: no position, angle or depth from `combined_hits` times may be `current`.

## Overleaf (tracked changes for Stephan)

Each paper is its own Overleaf project, kept in step with `papers/<paper>/` by `git subtree`
(`overleaf.sh`). The repo stays the home of the figures and scripts. Overleaf is where people edit and review.

**Link a paper (once):**
1. In Overleaf, create a **Blank Project** (e.g. "MX17 Paper I"). Then go to Menu → Integrations → Git and copy
   the URL (`https://git.overleaf.com/<id>`).
2. Generate a token: Account Settings → Git integration. When git asks, the username is `git` and the password
   is the token. To store it once: `git config --global credential.https://git.overleaf.com.helper store`
   (plain text in `~/.git-credentials`) or libsecret.
3. `papers/overleaf.sh link paper1 https://git.overleaf.com/<id>`. This replaces the blank project's files with
   ours as a fast-forward and records the link in this repo. Commit any local changes first.
   It also adds the URL to `papers/overleaf_remotes.txt` (commit it): on any other machine or clone, `overleaf.sh`
   adds the `overleaf-<paper>` remote from that file on first use, so nothing needs setting up there.
4. In Overleaf: Share → add Stephan as Editor. Turn **Track changes** on for everyone (Review → Track changes).
   In the project settings, choose pdfLaTeX, and choose `main.tex` as the main document.

**Day to day:**

    papers/overleaf.sh pull paper1   # bring Overleaf edits into the repo (commit your own work first)
    papers/overleaf.sh push paper1   # send repo commits (new figures, text) to Overleaf
    papers/overleaf.sh sync paper1   # both

It never forces. If Overleaf moved on, a push is refused: pull first. Then push to `origin main` as usual.

A push also records the pushed commit as merged in the repo (a "join" commit with no file change; push `origin main`
afterwards so other machines have it). Before 2026-11-24 it did not, and the next pull after every push conflicted on
the lines just pushed (the "add/add bridge conflict"). If that happens on a project pushed by an older copy of the
script, `papers/overleaf.sh adopt <paper>` records Overleaf's tip as merged. It refuses unless Overleaf's text equals
a version the repo already committed, so it can never drop an Overleaf edit.

**Since 2026-11-24 (evening) a push does not use `git subtree split`.** The join commits of the first version carried
git-subtree trailers. A join is copied to Overleaf with the next push, so the same trailers appeared twice in the
history, and `git subtree split` stopped with `fatal: cache for <commit> already exists!`. A push now sends one commit
with the repo's `papers/<paper>` tree and Overleaf's tip as its only parent (`overleaf_commit` in the script). It is
still a plain fast-forward, and it is still refused unless every Overleaf commit is merged in the repo, so no Overleaf
edit can be lost. Joins no longer carry trailers. The section below on the recursion limit applies only to the
one-time `link`, which still uses `git subtree split`.

**"Maximum function recursion depth (1000) reached"** (seen on the laptop, 2026-10-23): git runs `git-subtree`
under dash, which caps recursion, and this repo's history is deep enough to hit it. Run the split under bash, then
push the split commit (still a plain fast-forward, never forced):

    D=$(mktemp -d); for f in /usr/lib/git-core/*; do ln -s "$f" $D/; done
    rm $D/git-subtree; sed '1s|.*|#!/bin/bash|' /usr/lib/git-core/git-subtree > $D/git-subtree; chmod +x $D/git-subtree
    split=$(GIT_EXEC_PATH=$D git subtree split -q --prefix=papers/paper1)
    git fetch overleaf-paper1 && git merge-base --is-ancestor overleaf-paper1/main $split && git push overleaf-paper1 $split:main

### Shared editing with Stephan: rules and protections (2026-11-06)

Claude edits the repo copy and Overleaf is a separate copy, so nothing Claude does appears as a tracked change,
and a push can reload a file under someone who has it open. `overleaf.sh` now guards this:

| command | what it does |
|---|---|
| `status <paper>` | read-only: Overleaf-only commits (who, when), any hold, the files a push would change |
| `pull <paper>` | tags HEAD `overleaf-backup/<paper>-<time>` first; on a conflict **aborts the merge**, leaves the repo clean and lists the files |
| `push <paper>` | fetches first; refuses if Overleaf has edits the repo has not merged (it lists the commits and the files they changed) or if a hold is set; prints the files it changes. The 30-minute guard and `--now` were removed on 2026-11-24 (Dylan): the guard read the git bridge's commit time, which a fetch resets, so it blocked pushes when nobody was editing |
| `hold <paper> "why"` / `release <paper>` | tracked flag `papers/.overleaf-hold-<paper>`: blocks every push, on every machine, while Stephan works |

Rules for Claude (also in the project `CLAUDE.md`):
1. `status`, then `pull`, before editing any paper text. Pull again right before a push.
2. Never remove a hold and never resolve a pull conflict without Dylan saying so. Report it.
3. Don't edit a `sections/*.tex` that Overleaf changed since your last pull, unless Dylan asked for that section.
4. Push small and often (a section or a figure at a time), not one big push at the end of a session.
5. Figures are generated (`figures/*` from `make_figures.py`): if Stephan changed one in Overleaf, don't regenerate over it; ask.
6. Say in the report which files were pushed, so Stephan can look at them in Overleaf's history (they are not tracked changes).

Rules for Dylan and Stephan: Track changes on; accept or reject before a pull; Stephan says when he is in a
section, and Dylan runs `hold` for longer sessions. Overleaf history (Menu > History) shows every Claude push.

**Tracked changes are an Overleaf-only feature.** The git bridge carries the plain text, not the review
markup. So:
- Accept or reject Stephan's tracked changes in Overleaf before you pull.
- Don't push repo edits to a section that still has pending tracked changes or comments. Edit that section
  in Overleaf instead. New figures are always safe to push.

## Paper I v2 (`paper1_v2/`, 2026-11-10)

A reorganised copy of Paper I, made after the audit in `paper1_audit/`. `paper1/` stays the version shared with Stephan.

- **Order:** introduction, why the angle (new), chambers, setups and reconstruction, drift velocity/gap/gas, tracking
  (angle, position, time, gain), operating point and efficiency, two particles, what a straight-track reconstruction
  misses (new), the chamber as built, summary with a five-chamber table. Appendices A-F; F holds the text moved out of
  the body, for Dylan to keep or cut.
- **Figures:** `.venv/bin/python papers/make_figures.py paper1_v2`. Reused figures keep their paper1 producer; new ones
  have their script in `paper1_v2/figs/make_*.py` and write to `paper1_v2/figs/out/` (pdf + a json of the numbers).
  `paper1_v2/figs/AGENT_RULES.md` is the brief the figure agents worked to.
- **Figure width (standard from 2026-11-14, Dylan):** every figure spans the full text width. Draw it with
  `ps.fig_for('full', ...)` (6.1 in, the JINST text width; ~6.2 in as a PDF) and include it with
  `width=\linewidth` (or a plain `\figorbox{id}{...}`), never a fraction of it, so all figures print with the same
  type size. A figure that has too little to fill the width gets another layout (panels side by side), not a smaller
  include; a tall one gets a shorter height. Only images that share a row (`\hfill`) are exempt. `make_figures.py
  paper1_v2` ends with a width check that lists every exception (include width, and PDFs under 6.0 in wide).
- **Spelling and references (2026-11-19, Dylan):** US spelling everywhere, text and figure labels (ionization,
  center, color, gray, neighbor, normalized, modeled, aluminum, toward). "figure 3", "section 5" are lower case in
  running text and capitalized only at the start of a sentence (`\cref` / `\Cref`), as JINST prints them; the
  `\crefname` lines in `main.tex` set this. Check rendered figure text with `pdftotext figures/*.pdf`.
- **Numbers:** disagreements between places were run down in `paper1_v2/NUMBERS_RUNDOWN.md`,
  `paper1_v2/figs/out/two_particle_numbers.md` and `paper1_v2/figs/out/gain_scan.json`. Decisions left for Dylan are
  `\askDylan` boxes in the text.
- **Build:** `cd papers/paper1_v2 && ~/bin/latexmk -pdf main.tex` (47 pages with the draft notes hidden, 60 with them).
- **Two-track separation** (section 8.4): run 2026-11-11 as condor cluster 4666850 (8 jobs, 8 normal exits, no errors;
  code `~/x17rerun/code_2a99f017_twotrack`, a trimmed archive; outputs EOS `x17rerun/paper1_v2/two_track/`, local copy
  `~/work_data/claude-jobs/v2_twotrack/batch`). Figure: `make_two_track_separation.py plot --work <dir> --prefix run`.
- **Overleaf:** one project only, "MX17 Paper I" (`https://git.overleaf.com/6ad61186fe591228d14dac68`, shared with
  Stephan), which mirrors this folder: `papers/overleaf.sh status|pull|push paper1`. The separate v2 project
  (`6af3a464...`, linked 2026-11-11) was retired on 2026-11-25 after a check that all its Overleaf edits are in the
  repo and in "MX17 Paper I"; Dylan deletes it. Its history stays in the repo (the merged "Update on Overleaf" commits).

## The feedback note and drafting from it (Paper I, from 2026-11-04)

Dylan's hub note `~/.claude-hub/notes/dylan/archive/Paper I Feedback.md` (for `paper1_v5`, from 2026-12-17: `Paper I v5 Feedback.md`; for the reorganised `paper1_v2`:
`Paper I v2 Feedback.md`, started clean 2026-11-11; `note_outline.py paper1_v2`) mirrors the paper's outline: one heading per
section, subsection, figure and table, numbered as in the PDF (figures keyed by their file id, as in `figures.toml`).

    .venv/bin/python papers/note_outline.py paper1            # dry run
    .venv/bin/python papers/note_outline.py paper1 --write    # regenerate the headings (then commit ~/.claude-hub/notes)
    .venv/bin/python papers/note_outline.py paper1 --aux <build>/main.aux   # also check numbers against a build

Run it with `--write` after any change that moves, adds or renames a section or figure. Whatever is written under a
heading moves with it. Notes under a heading that no longer exists (a renamed section) go to a final "Unplaced"
section, never deleted, and the script names them.

**In the note, Claude acts only on unchecked `- [ ]` items** (Dylan, 2026-11-06). Everything else (plain text,
drafts, checked `- [x]` items) is left alone until Dylan puts a `- [ ]` on it, e.g. `- [ ] translate 2.1`, so he can
draft without it being picked up early. Don't translate, act on or "tidy" a draft just because it is there.
`- [ ]` items are for Claude to do. When one is done, check it off (`- [x]`) and add
`  > 💬 claude · <date>: …` under it with the details. An unchecked item that already has a 💬 was reopened by Dylan:
read the line he added and do it again.
Plain text under a section or subsection heading is Dylan's draft, written however it comes.
Inside a draft, `[…]` brackets are Dylan's notes to Claude (questions, "check this", "get numbers from X"), never
paper text: act on them while translating, and answer any that stay open in an `\askDylan{…}` or the 💬 line.

**Translating a draft into paper text** (when a `- [ ]` item asks for a section):
1. `overleaf.sh pull paper1` first; don't touch a section with pending tracked changes in Overleaf.
2. Write the section in `sections/*.tex` from the draft: Dylan's content, order and claims, in paper prose. Add no
   claims of our own. Every number is checked against its source (the result file named in `\sectionstate`, or
   `rerun/PAPER1_NUMBERS_*.md`). If the draft and a source disagree, or the draft is unclear, use an `\askDylan{…}`
   rather than guessing. Existing text the draft replaces is replaced; existing text it doesn't cover stays.
3. Build, push to `origin main` and to Overleaf, then add a 💬 under the draft: where it went (file, section number)
   and anything changed or questioned. Leave the draft in the note; Dylan deletes it when he's happy.
