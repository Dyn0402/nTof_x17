# Paper II cross-paper audit (tag: crosspaper), 2026-12-21

Scope: `papers/paper2` (main.tex, sections/, tables/tiers.tex, refs.bib, OUTLINE_PLAN_2026-11-05.md, collection/INDEX.md)
against Paper I v5 + technical report (TR), Paper III (`tpc_mixing_review`), the split decisions, the ledger and the
analysis sources. Read-only; nothing in the repo was changed. Paper III sections were last edited 11-20; Paper II text
11-18 with edits on 11-20 and 12-18 (`18a74546`).

Paths: P2 = `papers/paper2/sections/`, P1 = `papers/paper1_v5/sections/`, TR = `papers/paper1_techreport/sections/`,
P3 = `papers/tpc_mixing_review/sections/`.

## 1. Findings

### 1a. Headline numbers that now contradict Paper I (same chambers, same events, same reconstruction)

| Paper II location | Paper II says | Current (number + source) | class | action |
|---|---|---|---|---|
| main.tex:35-37 (abstract), P2 09:5-6, 10:6-7, tab:fleet 09:22-26 | A 0.99/0.90, B 1.05/1.13, C 1.26/1.51, D 1.23/1.46, E 2.41/2.08°; "0.9 to 1.1° on the two uniform chambers" | Paper I quotes, after the bench re-finalization of 11-24 (per-mounting spline map of the drift direction, cross-validated in 5 time blocks): **A 0.76/0.69, B 0.80/0.90, C 1.08/1.35, D 1.03/1.15, E 2.33/2.02** (P1 04_angle.tex:39,75-76; `papers/paper1_v2/figs/out/angle_resolution_v2.json`; HANDOFF.md:905-918). Paper II's A/B values are exactly the json's `pass1_same_sample` (A 0.987/0.899, B 1.045/1.125), i.e. the bow-block-only arm. E differs (2.41 vs 2.33) because Paper I leaves out railed tracks. Paper I quotes 0.99/0.90 only as "with the quadratic correction of the bow alone" (P1 04:50-51). | STALE-NUMBER | Dylan decides the footing: (a) adopt the map arm and describe the map in §4.2 step 5 (it is a reconstruction constant fitted to the reference, TR `app:gapmap`), or (b) keep the bow-only arm and label it as such everywhere ("with the bow correction only; with the per-mounting map of [paperI] 0.76/0.69"). Either way the abstract "0.9 to 1.1" must change or be qualified. |
| main.tex:40, P2 05:12-13, 10:15 | "The resolution is three times the limit set by diffusion" (0.99 vs 0.34°) | Paper I: "A simulation of ideal events ... gives 0.3–0.5°. The measured resolution is therefore **1.5 to 2 times** larger" (P1 04:83-86). With the map arm 0.76/0.69 vs 0.34 it is 2.0–2.2×; vs the "every known effect" simulation 0.42/0.48 it is 1.4–1.8×. | WRONG (cross-paper contradiction) | Reconcile one ratio and one floor definition in both papers. Paper II owns the floor (decision (8), `paper2/HITS_DAQ_PLAN_2026-11-05.md:98-101`), so Paper I should cite Paper II's wording, which must first be re-based. |
| P2 05:12-13 | "flat in angle up to the 20° the reference tracker reaches"; 09:7-8 "flat in angle within 0.15° on A, B and D" | Paper I: 0.65–0.85° between −16 and +16°, rising to **0.9–1.1° in the outer 4°** (P1 04:58-60; `angle_resolution_v2.json` by_ref_bin, −19° bin 1.07). | NEEDS-CAVEAT | Say "within ±16°", or quote the edge bins. |
| P2 09:8-9 | "best at the low end of each chamber's gain scan and degrades by 30 to 50 % towards the top, as more of the charge saturates" | Paper I: HV_resist 425→490 V, "the angular resolution, the position resolution and the efficiency do not change" (P1 08:35-38). Source json `quoted_elsewhere.hv_scan_A_1000Vdrift`: s68 X 0.91–1.03, Y 0.80–0.96 over 425–505 V; 1.13–1.31 only at 515–525 V. | NEEDS-CAVEAT | Restrict the degradation to ≥ 515 V (above the long-run voltages), else the two papers read as contradicting. |
| P2 06:15-16, tab:tiers W column (1.04/1.01) | "the waveform fit reaches 1.0°"; "the chamber's own resolution is in sec:floor" | The tier W values equal the json's `bow_off.s68_clip5` (1.044/1.012): **no bow correction and clipped at 5°**. Paper I says so in its own box (P1 04:96-97). Paper II never states either. Paper II also uses two s68 definitions (clipped at 5° in tab:tiers; unclipped in tab:fleet), Paper I only the unclipped one (P1 04:29-30). | NEEDS-CAVEAT | State in the tab:tiers caption that W has no bow/map correction and s68 is over |d| ≤ 5°. |
| P2 09:74 (outlook) | "Two tracks ... are reconstructed when their windows separate [paperI]; a joint fit of two tracks to one window exists and is not in production." | Paper I: "The reconstruction addresses the second configuration with a joint fit ... raises the detection of the muon from 41 to 54 %" (P1 07:40-43). Paper I's chamber A tables come from the two-track re-pass `Analysis_pass1_twotrack` (`select=cost`, `split_corrob=charge`; json `sources.A`; HANDOFF.md:1633; docs/PARAMETERS.md:201-203, "bench, from 2026-11-02"). TR T6 parks the development of that fit with "companion paper II, this report, or cut" undecided (TR T6_parked.tex:2-11). | WRONG | The joint fit is in the bench reconstruction Paper I uses. Rewrite; decide whether Paper II owns the joint-fit description (TR T6 item 1). |

### 1b. Known angle (0.98 ± 0.03)

| Paper II location | Paper II says | Current | class | action |
|---|---|---|---|---|
| P2 09:54-55 | "the reconstructed tan θ is **0.467 to 0.496**, that is 0.98 ± 0.03 of the stage value" | Recomputed from `rerun/paper1_spsfigs/results/known_angle.json` (13 rows ≥ 190 V/cm): mean ratio 0.981, rms 0.031, but tan **0.442 to 0.495** (ratios 0.93–1.04). 0.467–0.496 cannot average to 0.98 (it gives ≥ 0.98 per row). The README line `rerun/paper1_spsfigs/README.md:56` carries the same wrong range. | WRONG | Replace the range (0.44–0.50). |
| P2 09:53-54 | the 13 settings are "in Ar/CF$_4$/iC$_4$H$_{10}$" | 8 of the 13 rows are run 60, taken while the gas changed from CO$_2$ to CF$_4$ (json `gas` = "Ar/CO2->CF4 TRANSITION"; P1 A3:16 "Run 60 was taken during this change ... used only for the angle scale"). | NEEDS-CAVEAT | Say so; the v from the column makes it legitimate. |
| P2 09:52-55; P1 A3:74 "0.981 ± 0.03" | ±0.03 | ±0.03 is the rms over the 13 settings, not the error of the mean (0.008). Column v uses a 28.8 mm gap (README:54). The ratio scales as 28.8/g: **0.988 at the geometric 28.6 mm** that Paper I uses for chamber E at the SPS (P1 05:143, A3:91; README:58-59), 1.013 at the 27.9 mm of the SPS gas fit (docs/PARAMETERS.md:336), 0.958 at the bench product 29.5 mm (P1 05:57). | NEEDS-CAVEAT | The known-angle test is a test of the gap as much as of the angle (tan = w·T/g). State the gap used and carry a gap term; quote 0.988 if Paper I's 28.6 mm is the reference. Same fix in P1 A3:74 and P1 04:65. |
| P2 06:28-29 | "its accuracy at a known angle with an independent v is shown in~\cite{paperI}" | Paper I cites **Paper II** for it (P1 04:65 "0.98 ± 0.03 of the known angle~\cite{paperII}", A3:72-74 "reported in the companion paper ... only quoted here"). Paper III also cites it to Paper I (P3 05:185). | WRONG (circular) | Point to \cref{sec:knownangle}. Paper II owns it (OUTLINE R7; `rerun/paper1_spsfigs/README.md:23` "known_angle | II §8"). |
| P2 04:114-116 (askDylan) | CF$_4$ rows not re-fitted with Magboltz D_p | Still open: docs/PARAMETERS.md:97 "The CF4 rows were not checked"; `hits_daq/SPS_EXCESS_2026-11-18.md:103`. Applies to Paper I's quote too. | OPEN-FOR-DYLAN | — |
| P2 02:16, 09:51, tab:tiers rows | field labels 191/208/226/243 V/cm | These are HV / 28.8 mm. Paper I labels the same 700 V setting **245 V/cm** in fig:attach_charge (P1 05:141) and "96 to 243 V/cm" in A3:76-77. | STALE-NUMBER (minor) | One gap for chamber E at the SPS across both papers. |

### 1c. Model description and constants (ownership and wording)

| Paper II location | Paper II says | Current | class | action |
|---|---|---|---|---|
| P2 02:4-5 | charge "induces its signal through the resistive layer onto the two layers of readout strips below" | The readout is **one plane of 0.68 mm pads on a 0.78 mm pitch, a checkerboard of X and Y pads, each joined by a via to an X or a Y strip** (ledger row 90; P1 02_chambers.tex:27-34, "One readout plane of pads for an equal X/Y charge share"). Paper II's own X-asymmetry text needs the pads (P2 04:122). | WRONG | Describe the pad plane; the strips are routing. |
| P2 01:20, main.tex:35 | "a 30 mm drift gap" | Design 30 mm; measured A 28.19 ± 0.19 (geometric) / 28.4 ± 0.3, B 31.4, C 29.4, D 29.4, E 29.5 mm (ledger rows 137-138; P1 05:49-58). | NEEDS-CAVEAT | "a nominal 30 mm drift gap (28 to 31 mm as built)". Paper III uses 28.08 mm for all four chambers (P3 tab:chambers), a third set. |
| P2 04:63-64, tab:calib v column | "v is the gap divided by the duration of the charge column"; A 35.8, B 39.3, C 24.2, D 36.8, E 33.0 µm/ns | The gaps behind these v are `rerun/calib/physics_inputs.json`: **A 28.08, B 31.12, C 28.0, D 29.44, E 30.48 mm**, not Paper I's gaps (A 28.19/28.4, B 31.4, C 29.4, E 29.5). C differs by 5 %, E by 3 %. Paper II never says which gap. Paper I calls g/T the "timing velocity" and the slope of w against tan θ_ref the "angle-scale velocity" (P1 05:20-30); Paper II has neither name and calls the column the "charge column" where Paper I says "drift column". | STRUCTURE / NEEDS-CAVEAT | Name the gap per chamber (or cite Paper I's), and use Paper I's two names. |
| P2 04:70-75 (k_w text + askDylan) | "k_w is 1.00 to 1.08 ... the two velocities differ by a few per cent, in one direction" | Paper I interprets the ratio of the two velocities through the gap: v_angle × T = 28.4 ± 0.3 mm against the geometric 28.19 ± 0.19, "consistent to 2 %" (P1 05:49-54). So k_w × (gap used) is Paper I's "velocity × duration" gap. Paper I also has no k_w in its formula: tan θ = w/v_d (P1 03:76-77, 05:12) and w = w_0 + v_d tan θ_ref (05:28); its map adds a local scale S (docs/PARAMETERS.md:184). | STRUCTURE | Align eq. (tan) with Paper I's notation, or say in Paper I that its v_d in the angle is k_w·v. The askDylan "transfers vs tied to the reference" is still undecided, but Paper I's map is fitted to the reference, so Paper I has chosen "tied to the reference, cross-validated" (P1 04:46-49). |
| P2 04:65-68 (step 5) | angle mapping = w_0, k_w and the quadratic bow, "iterated once more" | The production angle on the bench now adds a per-mounting cubic-spline map of tilt and scale (`bow['phi']`, `wft/bow_phi.py`; docs/PARAMETERS.md:184-188; TR `app:gapmap`, T5_surfaces.tex:1-10, "installed in the bench tables"). PAPER1_ORGANIZATION_2026-11-30.md:170-171 already says this map "is reconstruction, and it could also go to Paper IIa". | STRUCTURE | Describe it in Paper II (owner) or cite TR app:gapmap. Tied to the first row of 1a. |
| main.tex:33-34, P2 04:49 | "Every constant is measured on the chamber's own data" | w_0, k_w and (in Paper I's arm) the map are fitted to the M3 reference angles. | NEEDS-CAVEAT | "on the chamber's own data and its reference tracks". |
| P2 04:59-61 | "σ0 = 0.30 mm ... from the beam measurement at normal incidence; left free on the bench it trades against the other constants and is not a measurement" | 12-17 study: σ0 depends on the t0 convention. Bench with t0 at the latency gives 0.17–0.32 mm (mean 0.26); chamber E in the beam with t0 at the column start 0.35 ± 0.01. Proposed quote **0.30 ± 0.05 mm**, with replacement text (`rerun/model_audit/followups/fc_sigma0_trade/REPORT.md:251-270`). docs/PARAMETERS.md:70 still says "SPS-measured; free bench σ0 is not a measurement". Proposal only, not adopted by Dylan. | STALE (wording) / OPEN-FOR-DYLAN | Adopt or reject the proposed wording. |
| P2 tab:calib D_RC; 02:28 askStephan | D_RC A 3.8, B 5.1, C 4.6, D 6.8, E 2.2 (×10⁻⁴ mm²/ns); "does it match the design?" | Same numbers as the TR "pass 1" column (TR T2_design_production.tex tab:rhosfit). The TR now converts D to a sheet resistance (1.39×10⁻³ mm²/ns at 1 MΩ/□, ±5 %) and gives two more readings per chamber (joint X+Y fit A 2.8, B 4.2, C 7.9, D 5.7, E 2.6; 3rd neighbour 4.3, 5.5, 3.7, 5.9, 2.8). It says the pass-1 D_RC absorbs any error of the fixed D_p (TR ~line 310). Paper I quotes the result as a sheet resistance (P1 02:168-179). | NEEDS-CAVEAT; askStephan answered by TR | Replace the box by a citation of paperItr app:rhos; add the TR's caveat that the pass-1 D_RC is conditional on D_p (C's three readings differ by 2×). Do not quote a sheet resistance: ledger rows 79/111 say "DECIDED 2026-12-18" per chamber (A 4.0 ± 1.0 ... E 5.6 ± 0.7), but its §9.6 (:203-204) and §10 (:231) still say "no value chosen". The ledger contradicts itself. |
| P2 02:19-20 | "The X view is not symmetric: ... larger by 0.07 to 0.085 of the leading strip ... ~\cite{paperI}" | Not in Paper I v5 (no "asymmetr" in P1 sections). It is in TR T2 `sec:xasym` (T2_design_production.tex:89-114), with another definition: a_Q = (Q₋₁−Q₊₁)/(Q₋₁+Q₊₁), A +0.165, B +0.08, E +0.08, D +0.19, C −0.02 (bench). The 0.07–0.085 is chamber E in the beam, as a fraction of the leading strip (`paper1_spsfigs/README.md:21`). | WRONG citation; NEEDS-CAVEAT | Cite paperItr. Use one definition or give both. |
| P2 04:119 | "On every June board the two neighbors ... are unequal" | TR: C averages −0.02, and the asymmetry "takes both signs on one board". | NEEDS-CAVEAT (minor) | "on every board, locally". |
| P2 04:120-128, :130-136 | copy 0.13 × and 110 ns late on A; simulation reproduces B, about half of E, not A's constant part; K = −0.77 ± 0.13; ≤ 44/116 µm | Identical to TR T2:95-113 ("0.13 times its size and about 110 ns late"; "about half of it on chamber E"; A constant −0.08 to −0.13). TR defers K to Paper II (T2:114, T6:9-11). `collection/INDEX.md` says "114 ns". | VERIFIED-OK (ownership clean) | Fix "114" in INDEX. |
| P2 04:9 and 04:132 | K = number of depth bins (tab:calib "depth bins K = 24") **and** K = −0.77 position factor | Same symbol, two meanings. | STRUCTURE | Rename one. |
| P2 05 (floor) | The remainder over the floor "is not identified"; the simulation has no pillars | Pillar study 12-20 (`detector_rnd/pillars/README.md`; ledger §0c): triangular 4.49 mm lattice, effective Ø 1.04–1.51 mm, 4–10 % of the area shadowed. Angle spread rises with the shadowed share of a track: B X 0.65 → 0.78°, C X 0.86 → 1.12°, A X 1.075 → 1.10 (to 1.28 in the most shaded bin) (`results/cost_{A,B,C,D}.json`). The simulation with pillars "gives the right order of magnitude", but is "too small for the most shadowed tracks of chamber A" (`make_report.py:42`). | NEEDS-CAVEAT (possibly NEEDS-RECOMPUTE) | Name the pillars as a measured partial contributor to the excess and as an ingredient missing from the floor simulation. See §3. |
| P2 02:21 | "outlast the 3.84 µs readout window" | Correct for the SPS (64 samples, P1 A3:17). The bench records 32 samples (1.92 µs; Paper III says so). | NEEDS-CAVEAT (minor) | "the 3.84 µs window of the beam data". |
| P2 04:107 | "three to four times slower than the bench gas" | Paper II never names the bench gas. Paper I: Ar/iC₄H₁₀ 95/5 throughout (P1 tab:datasets caption; memory paper1-scope-gas-bow). | STRUCTURE | Name it once (intro or tab:calib caption). |

### 1d. Citations to Paper I / TR: is the content there now?

| Paper II location | cited claim | where in Paper I/TR | verdict |
|---|---|---|---|
| 01:6 | micro-TPC mode | P1 01, 03 sec:reco | present |
| 01:20 | the MX17 chamber | P1 02 | present (but see pads, gap) |
| 02:20 | X view not symmetric | **TR** T2 sec:xasym, not P1 | wrong key → paperItr |
| 04:66 | bow | P1 09_as_built sec:bow, A2_bow | present |
| 04:122 | registration drifts across the board [paperItr] | TR T2:89-114 | present |
| 06:29 | accuracy at a known angle with independent v | P1 cites Paper II for it | circular (see 1b) |
| 06:54 | Run 1 and Run 2 | P1 03:116-120 | present |
| 09:6 | chamber E amplification not uniform | P1 03:99 "broken resistive strips which do not amplify", A3 sec:det4 | present |
| 09:36 | position dominated by scattering in the reference tracker | P1 08:9-18 (core 0.55/0.53 mm; pointing 0.24/0.21; scattering removed by χ²→0; intrinsic 120 ± 60 µm); TR app:positiondetail | present |
| 09:74 | two tracks reconstructed when their windows separate | P1 07 sec:separation (94–96 % above 18 mm; 74→53 % at 18→3 mm); but P1 also uses the joint fit | partly; the "not in production" clause is wrong |

What Paper I/TR cite to Paper II, and whether Paper II has it: model description (P1 03:76) yes; 0.98 ± 0.03 (P1 04:65, A3:72-74) yes; "1.0° without the map" (P1 04:83) yes, tab:tiers; "origin of the rest" (P1 04:86) yes, §5; footprint 0.38/0.39 field-independent (P1 A3:75-77) yes, §2 (0.377/0.390); X-asymmetry effect on position and angle (TR T2:113-114) yes, §4.3; Paper I's box asks Paper II to give the 0.56–0.65° clean remainder with its definition (P1 04:93-95): present at P2 05:20, but its definition (calibration runs, mean dependence removed, s68 within ±5°) is only half stated.

### 1e. Paper III (`\cite{paperIIb}`) — sub-check

| Paper II location | claim | Paper III | verdict |
|---|---|---|---|
| abstract, 01:11, 03:19, 03:28, 06:21, 06:62 | bias measured, its law, decomposition, what a hit readout must record | P3 02, 05 (A, B, D, E; C left out, 92 % saturated), 07:18-23, 06:102-126 | present |
| 06:38 | "Two thirds of the beam planes" have far hits | P3 05:188-191: **60–65 %** | STALE-NUMBER (minor): "about 60 %" |
| 06:39-41 | in5 by far-hit count; χ²/dof twice | not in Paper III | the citation does not cover it; Paper II owns it (fine, drop the cite from that clause) |
| 06:42-43 | robust line 3–5 % steep, as the bench law predicts | P3 05:186-187, 1.03–1.05 | present, agrees |
| 06:3-6 (intent) | H1, H2a, H2c variants, estimator variants are in III | estimators and SPS H2c present; **H1, H2a and the H2c variants appear nowhere** | partly; fix the intent or III |
| refs.bib:30-33 | key `paperIIb`, title "One time per channel: ... micro-TPC readouts", note "Companion paper" | P3 main.tex:33 title ends "..., measured"; P3 calls itself Paper III (main.tex:1). Key kept as paperIIb on purpose (papers/README.md:25). | NEEDS-CAVEAT: sync the title |
| P3 refs.bib | Paper III cites Paper II as "...resistive strips: why hit times fail, and a waveform forward model" (pre-split title) and Paper I as "...micro-TPCs for the X17 search at n_TOF: detector and performance" | Paper II's title: "...resistive strips with a waveform forward model"; Paper I v5: "...design, production and performance" | STALE (in III) |
| P3 cites Paper II for content Paper II lacks | residual-bootstrap extraction (P3 05:127); single-slope ratios 1.27/1.37/1.42/1.53 for E/A/B/D (05:140); "E's model over-predicts its hit bias" (05:144); kernels σ0 0.25 with k1 0.06 (X) and 0.12 with 0.09 (Y) (05:285); chip-boundary channel-map test (05:245); floating-strip imaging ~1 %/side (05:288); "about a second of CPU per projection" (06_remedies:122; Paper II's R10 is open) | absent from Paper II | STRUCTURE (III-side): III must own these or Paper II must add them |
| P3 05:238-239 | "550 µm strip width" | ledger row 101: 486 ± 5 on 780 ± 3 µm, locked 12-16 | WRONG (in III) |
| shared numbers | D_p, D_RC (A, B, D, E), v_A 35.8, σ0 0.30, H2c 1.20/1.28, W 1.0, SPS H2c 1.5–2.0 vs W 1.0–1.1, third beyond 5° | agree | VERIFIED-OK |
| Paper III k_w | 1.037 (X), 1.015 (Y) for A | inside Paper II's 1.00–1.08 | VERIFIED-OK |

### 1f. Drafting boxes (item 4) — sub-check, my verification of the key ones

| box | answer / status | source |
|---|---|---|
| main.tex:23 `\tbw` author list (C4) | open. D08: Dylan first author; no list. Paper I v5 has one since 12-16 (Neff; Aune, Mandjavidze, Dannely-Lamborion, Papaevangelou). | `paper_split_decision/DECISIONS_2026-11-13.md` D08; `paper1_v5/README.md` |
| 02:26 askDylan gain invariance 1–3 % (run_66) | open; the only source is 08-05, on ZS hit amplitudes and another sharing definition (0.41/0.52), never redone on pass 1 | `sps_beam_test_26/analysis/EXTRACTION_2026-08-05b.md` §9 |
| 02:28 askStephan D_RC vs design | answered in substance by TR app:rhos (see 1c). Insulator in the box (25 µm polyimide + 28 µm prepreg) matches the ledger (row 88, 53 µm nominal). | TR T2:257-380 |
| 02:32-34 sharing_cartoon | replace: the figure is the July schematic with c1 ≈ 0.5 and "+ one-sample delay", the retired delayed-copy picture CLAUDE.md forbids; Dylan picks redraw or panel (b) of fig:forward_model | `papers/paper2/figures/sharing_cartoon.pdf` |
| 04:54 `\tbw` template sentence | not written; material: `measure_templates` = two brightest unsaturated strips (≥ 500 ADC) of tracks with \|tan\| ≥ 0.22, aligned at 50 % rise and averaged; 4–7 % too wide, kept by the 10-29 decision | `wft/calibrate.py`; `rerun/calib/templates/TEMPLATE_STUDY.md:45` |
| 04:72-75 askDylan k_w | undecided; Paper I's map arm has effectively chosen "tied to the reference, cross-validated" | see 1c |
| 04:114-116 askDylan CF₄ D_p | open | see 1b |
| 06:3 `\intent` | scope note; names H0 for SPS rows where the table uses "hit line with the row's v" | — |
| 09:38 `\analysis{R10}` | open; no result anywhere; JOURNAL_STRATEGY:57 puts it in an appendix | — |
| 09:79 `\tbw` outlook | open. Material: κ = v_angle/v_t from A–C cosmic lines (A .968/.973, C .978/.979) replaces k_w at n_TOF (docs/PARAMETERS.md:156); "C3" = PAPER_PLAN tripwire, unanswered. CLAUDE.md blocks n_TOF physics comparisons until Paper I is done, so keep the outlook to method. | `mx_june_cosmic_qa/PAPER_PLAN.md:107-108` |
| P1 T6 (TR) parked: joint two-track fit, veto rescue, earlier pairing | "companion paper II, this report, or cut" undecided | TR T6_parked.tex:2-11; PAPER1_ORGANIZATION:161 |

### 1g. OUTLINE_PLAN_2026-11-05.md and collection/INDEX.md (item 6)

| item | status | source |
|---|---|---|
| Lines 3-12 | garbled paste; second claim block still says "delayed copies of its neighbours'" (retired wording) | the file itself; CLAUDE.md |
| "The .tex \tbw text still carries the old values" | done (§2 has 0.377/0.390, 0.19/0.26) | P2 02:16-17 |
| `\requote{1.15–2.51}` | done with pass-1 numbers, which are now themselves superseded by Paper I's map arm | 1a |
| "Companion to papers/paper1" | stale: working Paper I = paper1_v5 + paper1_techreport | paper1_v5/README.md |
| §7 → III, §8 → §9, R3, R6, R7, R9, X1, forward-model diagram | done | P2 sections |
| R5 tier figure | superseded by tab:tiers; `figures/tiers_benchmark.pdf`, `ladder_compression.pdf`, `threshold_neighbours.pdf` unused | build |
| R10 | open | — |
| Known-angle geometry figure | **wrong file**: `figures/known_angle_geometry.png` is a Y-view bar chart (±2/±1, cluster extent, delay asymmetry, labelled 25.64°), captioned "Chamber E turned by 25.4° in the SPS H4 beam" (P2 09:59-64). Checked by eye. | figure |
| Limitations "X ±1 asymmetry unexplained" | stale: attributed to strip registration | TR T2 sec:xasym |
| Decisions for Dylan 3–6 | **all answered 2026-11-08**: (3) "det3 carries the paper, det4 where SPS adds something, others only if interesting"; (4) floor in Paper II; (5) depth-bin paragraph (done, §5); (6) mount angle 25.4° = measured yaw (done). Not marked in the outline. Decision 3 is in tension with the draft, which headlines all five chambers (abstract, tab:fleet, fig:fleet). | `papers/paper2/HITS_DAQ_PLAN_2026-11-05.md:98-101`; hub `projects/mx17/done.md:191-195` |
| collection/INDEX.md | stale: "Gaps" still lists forward_model and toy_floor (exist since 11-18) and known_angle_geometry (wrong file); §6 "What a hit readout must record" now III; collection `event_waveforms` differs from the paper's (md5); "114 ns" vs tex 110 ns. kernel_forms, known_angle, fleet are byte-identical to the paper's. | INDEX.md vs figures/ |

### 1h. Style (item 7)

Against `papers/WRITING_STYLE.md`: about **41 semicolons and 39 colon joins** in running text (counted outside math,
comments and drafting boxes, captions included). Worst offenders: P2 01:24-27 (the outline: one 78-word sentence with
four semicolons); 06:39-41 (67 words, two semicolons); main.tex:37,40; 04:6-9 and 04:21 (colon joins); 05:26,34;
09:5-6 (semicolon list of chambers); 10:8,16. 39 sentences exceed 45 words. Terms used before definition: "pass 1"
(tab:tiers caption), "calibration runs" (05:14), "the bench gas" (04:107), "charge column" (Paper I says "drift
column"). Spelling is British ("neighbour", "ionisation", "characterised", "centimetres") except 04:119 "neighbors";
Paper I and the TR are American ("neighbor", "analyzing"). Pick one for the series.

### 1i. Build (item 8)

A copy built in `/home/dylan/.claude/jobs/041bfb1e/tmp/audit/crosspaper/build/` (pdflatex, bibtex, pdflatex ×2):
**14 pages, no errors, no undefined references or citations, bibtex 0 warnings**. One overfull hbox (10 pt) in the
askStephan box of P2 02:28 (todo list). Three figures in `figures/` are not used (above). The repo's own `main.pdf`
(12-18) is current.

## 2. Verified still correct

- Kernel fractions: 0.377/0.390, ±2/±1 0.19/0.26, same within 0.01 at 156 and 96 V/cm, ~2100 tracks/view
  (`rerun/paper1_spsfigs/README.md:21`); Paper I A3 rounds to 0.38/0.39 (consistent).
- Angled kernel X 0.43/0.35 vs 0.43/0.36 flat (README:22, d425 row).
- D_RC and D_p per chamber = TR pass-1 column and `rerun/calib/physics_inputs.json`; D_p agrees with Magboltz on A and
  E in both papers.
- t0: bench pinned at the trigger latency (10 ns clock phase), free in the beam: P2 04:55-56, P1 03:70,
  physics_inputs `t0_prior_sigma`.
- SPS gas: CO₂ rows Ar/CO₂/iC₄H₁₀ 93/5/2, D_p 0.005 (0.0049–0.0054) on the 93/5/2 grid (`d993761a`); runs 57, 59 CO₂
  (P1 A3 table and comment).
- Chamber names A–E, five chambers on the Saclay bench vs M3, E alone in SPS H4: ledger row 171, P1 03.
- 0.78 mm pitch, DREAM 60 ns: ledger row 90, P1 tab:parameters.
- Insulator 25 µm polyimide + 28 µm prepreg = 53 µm: ledger row 88.
- Stage angle 25.4° = measured yaw, configuration 25.64°: P1 03 comment, decision (6).
- Hit line on A 2.1° (X), 2.6–2.7° (Y) = Paper I 2.1/2.7 (P1 04:82).
- Drift-field scan 0.87–1.00° over 166–366 V/cm (json: 167–367, X 0.92–0.97, Y 0.87–1.00).
- Position core widths 430–620 µm (waveforms) bracket Paper I's A 0.55/0.53 mm.
- K = −0.77 ± 0.13 is in Paper II only; TR defers to it; no other K exists (comment P2 04:137-140).
- Paper I's v_A 35.8 µm/ns (Run 1) = tab:calib.
- Paper II builds clean.

## 3. NEEDS-RECOMPUTE

1. **Fleet table and abstract on the map arm** (if Dylan chooses it). No new reconstruction is needed: the map1
   angle columns exist for all 156 bench rows (EOS `Analysis_pass1/<row>/wft/map1/`; HANDOFF.md:913), and
   `papers/paper1_v2/figs/make_angle_resolution_v2.py` already writes A–E. Cost: minutes. It moves the headline
   (A 0.99/0.90 → 0.76/0.69).
2. **Floor budget (§5) re-based on the map arm**, so that "N times the floor" agrees with Paper I.
   `rerun/paper1_floor/` (budget, bootstrap) on the map1 columns; desktop, under an hour. It moves the abstract
   and conclusion ratio (3× → ~2×). Note that §5's "calibration-run convention" (A 0.81/0.73, mean dependence on
   angle and position removed) is already close to the map arm (0.76/0.69). The budget may change little in
   substance, while the headline ratio does change.
3. **Pillars in the floor simulation.** `detector_rnd/pillars/toy.py det3 1. 840 bench` + `toy_ana.py bench`
   (8 min on 14 cores, README:24) already runs the floor toy with the measured lattice. Comparing it with
   `ws_floor` gives the share of the remainder the pillars explain. It could move the "not explained" statement in
   §5 and the conclusions. It will not move the angle headline.
4. **Known-angle gap term.** Re-run the `known_angle.json` summary at 28.6 mm (and the 27.9–29.5 bracket). This is
   arithmetic on the existing json: seconds. It moves 0.981 → 0.988 (28.6 mm), and the quoted range must be fixed
   anyway (0.442–0.495).
5. CF₄ known-angle rows with the Magboltz D_p (open askDylan 04:114): a re-reconstruction of the SPS CF₄ rotated rows.
   Condor-scale, but small (a few rows). Expected effect ~1–2 % on w (the CO₂ analogue moved 1.6 %). That is within
   the ±0.03.
