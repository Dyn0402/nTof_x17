# Paper I: length and organization, compared with similar papers (2026-11-30)

Question (Dylan): Paper I is long, and the detector needs a lot of explanation before the first result. How do
similar papers handle this, and is there a better organization?

This note is a proposal. Nothing in `papers/paper1_v2/` was changed.

**Outcome (Dylan, 2026-11-30):** the appendices go to a JINST Technical Report, and the reordered version was built:
`papers/paper1_v3/` (Paper I) and `papers/paper1_techreport/` (the report). `papers/paper1_v3/README.md` has the map of
what moved and the lengths reached. Gas first or performance first is still open.

## 1. Where Paper I stands

The numbers are from a clean build of `paper1_v2` (drafting notes off, `\draftnotesfalse`).

| | pages | words (approx.) |
|---|---|---|
| body, Sections 1–11 | 37 | 19,700 |
| appendices A–H | 28 | 15,200 |
| total with references | 68 | 35,000 |
| figures | 32 | |

| milestone | page |
|---|---|
| first measurement (Section 5, drift velocity) | 14 |
| headline number (Section 6, angular resolution) | 18 |
| efficiency (Section 7) | 24 |
| summary table of the performance (Section 11) | 37 |

The draft with the notes on is 81 pages. That is the number I quoted before, and it overstated the length.

## 2. What similar papers do

Two surveys read the full text of 27 instrument papers (arXiv versions). The first covered Micromegas and small-TPC
detector papers. The second covered pair spectrometers and small-experiment detector papers, and the JINST guidelines.
Journal references marked "from memory" by the surveys were not checked.

### Length

| paper | pages | first result at | appendix |
|---|---|---|---|
| BONuS12 RTPC (arXiv:2402.01904), 24 authors | 23 | 83 % | none |
| sPHENIX TPOT (2403.13789), 40 authors | 35 | 63 % | none |
| PandaX-III TPC (1804.02863), 26 authors | 28 | 60 % | none |
| T2K ND280 TPCs (1012.0865), ~89 authors | 34 | 45 % subsystem, 82 % system | none |
| HARPO pair TPC (1706.06483), 30 authors | 28 | 29 % | none |
| PIENU detector (1505.02737), 27 authors | 16 | table on p. 3, data at 38 % | none |
| µ-RWELL (1411.2466), 4 authors | 11 | 36 % | one (a model) |
| T2K ERAM beam test (2106.12634) | 32 | 31 % | none, three companion papers |
| MEG II design / performance (1801.04688, 2310.11902) | 64 / 43 | 13 % / 9 % | none |
| ALICE GEM TPC upgrade (2012.09518) | 88 | 22 % | none, 16 tables |
| **Paper I (clean build)** | **68** | **21 % (38 % of the body)** | **28 pages** |

Three things follow from this table.

1. **The total length is the outlier.** A detector paper from a group of 10–40 authors has 23–35 pages. Only papers
   from large collaborations reach 60–90 pages.
2. **The appendices are the larger outlier.** Of the 27 papers, one has an appendix, and it is a short model
   derivation. A block of 28 pages of appendices has no precedent in this sample. Other groups put that detail in
   companion papers, in earlier papers that they cite, or in a JINST Technical Report.
3. **The position of the first result is not a problem.** Papers that describe the whole detector first reach their
   first result at 60–83 %. Paper I reaches its first measurement at 38 % of the body. What comes late in Paper I is
   the headline. The angular resolution is on page 18 and the summary table is on page 37.

### How the papers with early results do it

1. **An early table of parameters and performance.** PIENU has it on page 3 and the HPS test-run paper on page 4. The
   reader has the headline numbers before any hardware section. None of the Micromegas papers does this.
2. **Requirements stated first, and answered one by one.** T2K has a "Tracking performance requirements" subsection in
   its introduction. BONuS12 gives a numbered list of design goals in the introduction, and its performance section
   answers the list. The fissionTPC paper has a table of the requirements that the design must meet.
3. **Each setup or subsystem carries its own measurement.** T2K, ALICE, MEG II and PIENU end every subsystem section
   with its own performance subsection. TPOT and PandaX-III order the performance by test setup, and each setup is
   described in one paragraph just before its results.
4. **Tables in place of prose.** BONuS12 has 7 tables and ALICE has 16. The dimensions of the detector are in a table,
   and the text describes only what the table cannot.
5. **A short calibration section between the description and the performance.** BONuS12 has drift velocity and gain in
   two pages.

### What JINST says

The quotes are from the JINST "about" page (<https://jinst.sissa.it/jinst/help/JINST/JINST_about.jsp>).

- On length: "Length should be appropriate to the information presented." There is no page limit.
- On Technical Reports: "Technical reports are a suitable complement to regular articles. Authors can include
  informative, detailed results on an instrument, measurement technique, or data analysis method." A Technical Report
  does not need to be novel. It needs to be relevant to the community.
- JINST has published companion papers with consecutive article numbers (MicroBooNE signal processing I and II,
  JINST 13 P07006 and P07007) and a detector paper with two performance companions (NEXT-White, 30 + 20 + 14 pages).

## 3. Proposed organization

The proposal has three parts. The first two do not remove any result from the body.

### 3.1 Give the reader the answer on page 3

Merge Section 2 (the requirement) into the Introduction. End the Introduction with a new Table 1 that has one row per
requirement: what the search needs, what the chamber measures, and the section that shows it. This is the present
summary table of Section 11, cut to chamber A and to the quantities of the requirement. The full five-chamber table
stays in the conclusions.

### 3.2 Reorder: performance first, then what the performance rests on

Today the paper follows the order of the analysis: gas, then tracking, then efficiency, then pairs, then limits, then
the bow. The tracking section already refers forward to the bow in Section 10, so the order is not strictly logical
now either. I propose the order of the requirement instead. The angle and the efficiency come first. The calibration
and the as-built geometry follow as the explanation of how those numbers are obtained and what limits them.

| new | title | from (v2) | pages |
|---|---|---|---|
| 1 | Introduction and requirement, with Table 1 | 1, 2 | 3 |
| 2 | The chambers | 3 | 3.5 |
| 3 | Cosmic bench, data and reconstruction | 4.1, 4.3, 4.5 | 3 |
| 4 | Tracking performance: angle, position, time | 6 | 5 |
| 5 | Operating point and efficiency | 7, 9.1, map of 4.5 | 4 |
| 6 | Two particles in one chamber | 8 | 3 |
| 7 | Drift velocity, drift gap and gas | 5 | 3.5 |
| 8 | The chamber as built: bow and edges | 10 | 3 |
| 9 | From muons to electrons | 9.2, 9.3, 6.2 | 1.5 |
| 10 | Conclusions | 11 | 1.5 |
| | **body** | | **about 31** |

With this order the angular resolution is on about page 10 instead of page 18, and the efficiency on about page 15
instead of page 24.

The changes inside the sections are these.

- **Section 2, the chambers.** The five design choices stay, as a numbered list of two or three sentences each. Each
  item names the section that tests it: equal charge share in Section 6, resistive strips in Section 5, passivation
  and the unpassivated sides in Section 8. The verdict on each choice stays in the conclusions. This is the BONuS12
  device. The layer-by-layer prose of "Chamber layout" becomes one parameter table next to the existing section
  drawing. The production paragraph points to Appendix A.
- **Section 3, setup.** The SPS setup, its run table and its drawing move to the beam appendix. The paper already says
  that every headline number comes from the cosmic bench and that the beam is a cross-check. The beam appendix then
  holds the setup and its results together, as TPOT and PandaX-III do. This removes about 1.5 pages before the first
  result.
- **Definitions.** The list of Section 4.4 becomes a small table (interior, matched, angle scale, s68, voltages).
- **Section 4, tracking.** It opens with one paragraph that names the two ingredients of the angle, the drift velocity
  (Section 7) and the map of the drift direction (Section 8), and gives their size. The paragraphs "Where there is no
  map" and the chamber-by-chamber numbers can go to the summary table.
- **Section 5, efficiency.** The δ-ray subsection of the present Section 9 moves here, since it explains the largest
  loss class of 2.4 %. The efficiency maps of the five chambers move here from Section 4.5.
- **Section 9, from muons to electrons.** It keeps the simulated electron scattering in the gas and what the angular
  resolution means for a pair. It is the bridge to the n_TOF paper.

One real choice remains in this order. BONuS12 puts the calibration (drift velocity, gain) before the performance, as
the present Paper I does. That order is the more conventional one. I recommend performance first, since the gas section is
3.5 pages and the reader does not need it to understand the angular resolution.

### 3.3 Reduce the appendices from 28 pages to about 10

| appendix (v2) | pages | proposal |
|---|---|---|
| A Construction details | 2 | keep |
| B Efficiency: definition and loss classes | 7 | keep, cut to about 3 pages (one display per class in a single figure) |
| C Discharges and currents | 2 | Technical Report; one paragraph in new Section 5 |
| D Stability, and timing in detail | 3 | Technical Report; one paragraph in new Section 4 |
| E The bow: details | 3 | keep the referee checks (sign, alternatives), about 2 pages |
| F The mesh and the cathode of chamber A | 9 | Technical Report; one paragraph and one figure in new Section 8 |
| G The beam test of chamber E | 1 | keep, with the SPS setup from Section 4.2, about 2.5 pages |
| H Material moved out of the body | 2 | Paper IIa or cut |

The result is a paper of about 31 + 10 = 41 pages, with about 24 figures. That is at the upper end of the
small-group papers in the survey, and it loses no result of the present body.

Appendices C, D and F and the long form of E make about 15–18 pages. JINST's Technical Report section is made for
this material, and the JINST text calls a Technical Report "a suitable complement to regular articles". The Technical
Report would describe the as-built geometry of the chambers and their operation (gap surface, mesh and cathode, bow
checks, discharges, currents, stability). Paper I would cite it. The alternative is a public note or arXiv ancillary
files, which costs no review but is not in the journal record. Appendix F's part on the map of the drift direction is
reconstruction, and it could also go to Paper IIa.

## 4. What I do not recommend

- **Splitting Paper I into a design paper and a performance paper** (the MEG II model). The design part alone would be
  about 8 pages without results, and the papers that describe everything first are the ones with late results.
- **Full interleaving by subsystem** (the T2K and ALICE model). Their subsystems are separate pieces of hardware with
  separate tests. The results of Paper I are properties of the whole chamber. The partial version in Section 3.2
  (each design choice points to its test, the beam setup sits with the beam results) takes what transfers.

## 5. Decisions for Dylan

1. Performance before the gas section (my recommendation), or keep the gas section first?
2. Appendices C, D, F: JINST Technical Report, public note, or stay in Paper I?
3. Merge Section 2 into the Introduction with a Table 1, or keep Section 2 separate and add only the table?

## 6. Not verified

- Section-start pages of the surveyed papers come from heading positions in the arXiv PDFs. Figure counts are partly
  from caption counts.
- The surveys did not open the CLAS12 MVT paper, the ATLAS resistive-Micromegas paper of Alexopoulos et al. or the
  n_TOF X17 demonstrator paper (NIM A, 2024).
- The page budgets in Section 3 are estimates from the present word counts. They are not from a rebuilt draft.
