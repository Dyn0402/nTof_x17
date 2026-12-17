# Capacitances inside the MX17 readout board: the production stack-up against the old model

2026-12-14. Code and results in this folder. Labels: **[computed]** is our finite-difference solve, **[datasheet]** is a
manufacturer value, **[measured]** is from our existing data, **[literature]** is a published number, **[inference]** is
our reading.

## Update 2026-12-17: the resistive strips as built (486 µm on 780 µm, gaps over the pad centres)

The runs above used 550 µm resistive strips, and the "production" rows put them **centred on the pad columns**
("aligned"). Since 2026-12-16 the strips are 486 µm wide on the 780 µm pad pitch with the gaps over the pad centres
(ledger §2). Every strip therefore lies over the border of two pad columns: the "straddle" case, which is now the
real board everywhere (there is no beat). `cap_stack.py --esl-w` (default 486) reran the four resistive-strip cases
(`runs/runC_esl486_*.json`); `pulse_coupling.py` on them is `pulse_coupling_esl486.md`. Per readout strip, resistive
strips floating **[computed]**:

| case | total, L5 / L6 (pF) | to one same-view neighbour, L5 / L6 (pF) | direct neighbour pulse, all R_in, C_in, t_p | at 300 Ω, 1000 pF, 230 ns |
|---|---|---|---|---|
| **as built: 486 µm, over the column border** | **138.5 / 142.3** | **17.2 / 16.1** | **1.1–6.9 %** | **2.9–3.2 %** |
| 486 µm centred on the columns (not the real board) | 131.4 / 142.0 | 11.4 / 10.3 | 0.7–4.7 % | 1.9–2.1 % |
| 550 µm centred (the "production" rows below, 12-14) | 134.5 / 146.8 | 11.5 / 10.4 | 0.7–4.7 % | 1.9–2.1 % |
| 550 µm over the border (12-14) | 141.2 / 145.5 | 17.7 / 16.5 | 1.1–7.0 % | 3.0–3.2 % |

The narrower strip changes little (−2 to −3 %). The registration matters: with the strips over the column borders, a
floating strip couples the two columns under it, so a strip's capacitance to its neighbour is 16–17 pF, not 10–11.5,
and the direct pulse on a neighbour is about 3 % of the main peak, not 2–2.5 %. It is still a leading, derivative-like
pulse (lead 38–120 ns), about 4 times smaller than the measured 110 ns-late copy of 0.13. The grounded-ESL coupling of
a resistive strip to the comb under it drops from 66 to 58 pF. The technical report (T2b, T6) quotes the as-built row
since 2026-12-17. The sections below are the 12-14 analysis.

## The answer

The production stack-up changes the capacitances inside the readout board much less than the layer spacing suggests.
The copper layers are 100 µm apart instead of 264 µm. A naive scaling with one over the spacing would make every
capacitance 2.5 times larger. However, the board was laid out so that the buried copper of each pad sits under that same
pad, and the buses run under the gaps between pads. Two different strips therefore overlap across the 100 µm of
glass-epoxy only where an L5 bus crosses an L6 bus. These crossings are 98 × 98 µm and add up to about 1.8 pF per strip
(0.7 pF with the old spacing). The rest of the capacitance is the coupling between the edges of neighbouring pads on L4
and the coupling through the insulator under the resistive strips. Neither of these scales with the spacing between L4
and L7.

The result, per readout strip (256 pads, 399 mm), with the nominal permittivities **[computed]**:

- The total capacitance of a strip is 106-109 pF without the resistive strips, against 96-110 pF with the old stack.
  With the resistive strips floating it is 134-147 pF, against 121-138 pF. This is an increase of about 10 %.
- The capacitance to all strips of the other view is 78 pF, against 62-70 pF. This is an increase of 12 to 27 %.
- The capacitance to one same-view neighbour is 10-11.5 pF, against 6.6-10 pF. This is an increase of 10 to 50 %,
  depending on the layer and on the old reference.
- The capacitance between a resistive strip and the comb under it is 66 pF, against 51 pF (+30 %). This is the only
  quantity that follows the thinner insulator closely.

For cross-talk this means that the direct capacitive coupling between neighbouring strips grows by about a factor 1.5. It
remains a small, derivative-like pulse (0.7 to 4.7 % of the main peak, most likely 2 to 2.5 %) that leads the main pulse
by 40 to 120 ns. The conclusions and the ranking of mechanisms in the capacitive-coupling note do not change. For noise,
the strip capacitance grows by 10 to 15 pF, which adds about 80 e to an ENC of about 3300 e. The existing pedestals agree
with the computed capacitance but cannot tell the production board from the old model.

## What we computed, and how

**The solver.** `cap_stack.py` solves the Laplace equation on a 3D finite-difference grid for a periodic patch of the pad
matrix, from the mesh down to the back of the board. It returns the Maxwell capacitance matrix of every conductor in the
patch, and we scale it to one full strip. The patch has 4 × 4 pads, so that a strip's first and second same-view
neighbours are separate conductors. The lateral grid is 20 µm. The copper follows the gerbers
(`papers/paper1_v2/figs/render3d/mx17-readout-stack-3d.html`, `MX17_Geant/response/common/channel_map.py`):

- pads of 0.68 mm on a 0.78 mm pitch on L4, in a checkerboard;
- under every pad a plated via of 0.25 mm from L4 to L7, a 0.5 mm land on L5 and on L6, and a 0.65 mm land on L7;
- a 0.10 × 0.39 mm stub from the land to the bus, on L5 for the column combs (bus along y) and on L6 for the row combs
  (bus along x);
- 0.098 mm buses midway between the pad rows or columns.

A "column comb" is a strip whose bus runs along y, parallel to the resistive strips. The gerbers put it on L5 and call
it "TrackY". A "row comb" is a strip whose bus runs along x, across the resistive strips, on L6 ("TrackX"). Each strip
collects every second pad of its row or column, so 256 pads.

**The stacks.**

| | old model (cap3d.py, 2026-11-09) | production (B. Mehl, 2026-12-14) |
|---|---|---|
| mesh to resistive strips | 150 µm gas | 150 µm gas |
| resistive strips | zero thickness | 10 µm |
| insulator over the pads | 70.5 µm, ε 3.4 | 25 µm UBE Upisel (Upilex film, ε 3.35) + 28 µm EM-528 (ε 3.5) **[datasheet ε]** |
| pad copper (L4) | zero thickness | 30 µm |
| L4 to L5, L5 to L6, L6 to L7 | 264 µm each, ε 4.4 | 100 µm each, EM-370, ε 4.1 **[datasheet ε]** |
| L5, L6 copper | zero thickness | 17 µm |
| vias, L7 lands | none | 0.25 mm barrels, 0.65 mm lands, 30 µm |
| below L7 | ground plane, or nothing | 28 µm EM-528 + 25 µm UBE Upisel, then 5 mm Rohacell (ε 1.07) to the grounded aluminium |

The permittivity bracket is EM-370 3.9-4.4, EM-528 3.2-3.8 and Upisel (Upilex film) 3.2-3.5. The datasheets give EM-370 at 4.1 at
1 GHz. The upper end of the bracket allows for the usual rise of glass-epoxy permittivity toward the MHz frequencies of
the DREAM shaper **[inference]**. The prepreg over the pads is 28 µm, or 20.8 µm if the resin fills the gaps between the
pads during pressing (the README of the stack-up). We treat the resistive strips in three ways: left out, held at 0 V,
and floating (no net charge, but free to move charge along their width). Floating is the right limit at the DREAM
time scale for the total capacitance, since charge equalises across a 550 µm resistive strip (486 µm since 2026-12-16) in about 26 ns but spreads
along it only by about 0.5 mm in 200 ns **[inference]**. In the periodic patch a floating strip is an equipotential
along its whole length. This overestimates the coupling it makes between row combs that are far apart (we see 7.4 pF
between row combs two apart, which is not physical). For this reason the same-view neighbour values quoted below are
those of the nearest neighbour only.

**The like-for-like check.** We ran the old script, `papers/paper2/hits_daq/coupling/physics/cap3d.py`, again. It
reproduces its stored `cap3d.json` exactly. Our solver in its legacy mode (the old masks, grid and stack) reproduces
`cap3d.json` to 0.004 pF on all seven cases. We then changed only the rasterisation of the copper and the layer
assignment to that of the gerbers, with the old stack ("rebuilt, old stack" below). For a comb on the same layer the
rebuilt values differ from the note by −4 % to +4 %. The note put the column combs on L6, while the gerbers put them on
L5, and for that comb the difference reaches −7 %. We carry ±7 % as the uncertainty of the comparison between the note
and this report. Within this report, old and production are computed by the same code and compare to better than that.

**Grid and cell checks.** The conjugate-gradient solves converge (tightening the tolerance from 1e-8 to 1e-11 changes no
digit). A 2 × 2 and a 4 × 4 pad cell give the same totals to 0.2 pF. Refining the grid from 20 µm to 13 µm and 10 µm
raises every total by about 5 % for both stacks (old stack, column comb: 103.6, 107.0, 108.3 pF; production: 108.6,
112.2, 113.8 pF). The absolute values at 20 µm are therefore probably 5 to 10 % low. The ratio between the production
and the old stack changes by less than 0.5 %, and the neighbour capacitance by less than 2 %. So the comparison does not
depend on the grid.

## Old and new values

All values are per strip (256 pads, 399 mm), in pF, **[computed]** on the 20 µm grid. Where two numbers are given they
are the column comb and the row comb. The bracket for the production stack covers the permittivities and the 20.8 or
28 µm of prepreg.

| quantity | note (cap3d, 264 µm) | rebuilt, old stack | production, nominal | production, bracket |
|---|---|---|---|---|
| total, no resistive strips | 112 (L7 ground), 99 (no L7) | 104 / 110 (L7 ground), 98 / 96 (no L7) | 108.8 / 106.5 | 101-116 |
| total, resistive strips floating | – | 121 / 138 | 134.5 / 146.8 | 127-164 |
| total, resistive strips at 0 V | 149 | 143 / 149 | 163.8 / 161.4 | 152-184 |
| to all other-view strips, no resistive strips | 64 (L7 ground), 72 (no L7) | 62 (L7 ground), 70 (no L7) | 78.2 | 74-84 |
| to one same-view neighbour, no resistive strips | 6.8 (L7 ground), 9.5 (no L7) | 9.5 / 6.6 (L7 ground), 10.1 / 9.3 (no L7) | 11.3 / 10.2 | 9.7-12.1 |
| to one same-view neighbour, resistive strips floating | – | 9.8 / 6.9 | 11.5 / 10.4 | 9.9-12.3 |
| to the second same-view neighbour | – | 0.01-0.09 | 0.09-0.13 | |
| resistive strip to the comb under it | 48 | 51 | 66 | 62-80 |
| one column comb to one row comb, at their crossing | – | 0.12-0.13 | 0.15 | 0.15-0.16 |
| fraction of a resistive strip's charge imaged on the pads | 0.87 | 0.870 | 0.899 | 0.892-0.916 |
| image on the next column comb, per side, relative to the main image | ~1 % | 1.3 % | 0.8 % | 0.6-0.8 % |

The image fraction agrees with the prompt sum rule of the stack-up README (0.901 to 0.922 for the production insulator,
0.882 for the old one), which was computed there with a 1D model. Every number in this table comes from `tables.md` and
`results.json` in this folder.

**Where the change comes from.** We added the production features one at a time (column comb / row comb, no resistive
strips):

| step | total | to the other view | to one neighbour |
|---|---|---|---|
| rebuilt, old stack, no L7 | 98.1 / 96.4 | 69.7 | 10.1 / 9.3 |
| production spacing and permittivities, copper of zero thickness, no vias, no L7 lands | 82.6 / 78.7 | 56.0 | 9.2 / 7.4 |
| + copper thickness (30 µm pads, 17 µm strips) | 95.9 / 91.5 | 66.8 | 10.5 / 8.3 |
| + via barrels | 96.7 / 92.3 | 67.5 | 10.6 / 8.4 |
| + L7 lands | 108.8 / 106.5 | 78.2 | 11.3 / 10.2 |

The thinner board alone lowers the capacitance, by about 15 %. The edge coupling between neighbouring pads extends a
few hundred µm into the material on both sides of L4. The old model surrounded L4 with 790 µm of ε 4.4 below. The
production board has 356 µm of ε 4.1 and then Rohacell **[inference]**. The 30 µm thickness of the pads adds 12 to 13 pF,
because the pad edges face each other across the 100 µm gaps. The L7 lands add another 11 to 14 pF, because the lands of
the two views alternate on L7 with 0.13 mm gaps. The via barrels add less than 1 pF. These three steps make the
production board slightly larger than the old model, not the closer layers.

The environment behind the board hardly matters. Without any ground behind the board the totals change by less than
0.3 pF. A ground plane pressed against the back face would add 51 to 55 pF, but the chamber has 5 mm of Rohacell there.

## What it means for cross-talk

**Direct coupling between strips.** A charge pulse on one strip couples to its neighbour through C_is. Since a charge
amplifier holds its input near ground, the coupled charge flows back, and the neighbour sees a short, derivative-like
pulse. We reran the circuit model of the note (`pulse_coupling.py`, the model of `coupling/physics/net.py`) with the new
capacitances. With the note's inputs the model reproduces the note's table to 0.1 % of the main peak. The DREAM input
resistance R_in and input capacitance C_in are unknown and are bracketed as in the note (R_in 100-1000 Ω,
C_in 200-4000 pF). The shaper peaking time is 180 ns at n_TOF (DREAM register 1 = 0x891F in all 56 pedestal
configurations), inside the 120-230 ns bracket.

| capacitances | C_is, C_node [pF] | neighbour maximum / main maximum | at R_in 300 Ω, C_in 1000 pF, t_p 230 ns | lead of the neighbour peak [ns] |
|---|---|---|---|---|
| note | 6.8, 130 | 0.5-2.8 % | 1.3 % | 39-121 |
| rebuilt, old stack, resistive strips floating | 6.9-9.8, 121-138 | 0.5-4.2 % | 1.3-1.9 % | 38-122 |
| production, resistive strips floating, aligned | 10.4-11.5, 134-147 | 0.7-4.7 % | 1.9-2.1 % | 37-121 |
| production, resistive strip straddling two columns | 16.5-17.6, 141-146 | 1.1-7.0 % | 3.0-3.2 % | 38-120 |
| production, high ε, 20.8 µm prepreg | 11.1-12.3, 148-163 | 0.8-4.7 % | 2.0-2.2 % | 35-120 |
| production + 100 pF off the board | 11.5, 234 | 0.8-3.3 % | 1.8 % | 28-114 |

The direct coupling therefore grows from about 1-2 % to about 2-2.5 % of the main peak, and to 3 % where a resistive
strip straddles two columns. Its time structure does not change. It peaks 40 to 120 ns before the main pulse and has a
small undershoot. The second neighbour stays below 0.5 %. Full table: `pulse_coupling.md`.

**Cross-view coupling.** One column comb and one row comb share 0.15 pF at their crossing, which is 0.14 % of a strip's
total capacitance (0.11 to 0.14 % with the old stack). A signal on one view therefore puts at most about 0.1 % on any
single strip of the other view. The 78 pF that a strip has to all strips of the other view is spread over 512 strips.
It acts as a load to virtual ground, not as a path to one channel.

**Through the resistive strips.** A resistive strip centred on a column images 0.443 of its charge on that column comb
and 0.0024 and 0.0045 on the two neighbouring column combs. The coupling to the next column is therefore about 0.8 % per
side, against 1.3 % with the old stack. The thinner insulator localises the image under the strip. Where a resistive
strip straddles two columns (the 31.2 mm beat of the 0.80 and 0.78 mm pitches), it still shares its image about 1:1
(0.236 and 0.219). The beat prediction therefore does not depend on the stack-up.

**Time constants.** The capacitance per area between a resistive strip and the pads, c′, is 1.19 to 1.53 times the old
value. The repo infers the sheet resistance R□ from the measured charge spreading, and the spreading fixes the product
R□c′. So the across-width equalisation time τ_w = w²/(π²D) stays at about 26 ns, and only the inferred R□ falls, to about
0.9-2.2 MΩ/□. If R□ were instead held at 2 MΩ/□, τ_w would become 31-40 ns.

**The ranking of the mechanisms does not change.** In order of size at the neighbour: the geometric sharing of a
straddling resistive strip (0 to 100 %, mean about 22 %, same time), then the direct coupling (about 2-2.5 %,
derivative-like and leading), then the image of a centred resistive strip on the next column (about 0.8 %, same time),
then resistive strip to resistive strip (≲ 0.2 %).

## What it means for noise, and what the pedestals say

**The DREAM noise model [literature].** The TWEPP 2014 poster of the DREAM chip (Flouzat et al.,
https://indico.cern.ch/event/299180/contributions/1659618/) fits the measured ENC with

ENC² = α² (C₀ + C)² / t_p + γ² (C₀ + C)² + β² t_p + ENC₂²,

with α = 120 e·ns^½/pF, γ = 2 e/pF, C₀ = 30 pF, β = 25 e/ns^½ × (range / 100 fC)^½ and ENC₂ = 390 e × (range / 100 fC).
The same poster gives the linear form ENC = 6.27 e/pF × C + 996 e for the 200 fC range at 180 ns. At n_TOF every pedestal
was taken in the 600 fC range (registers 6 and 7 = 0xFFFF) at 180 ns. In this range the second-stage term, 2340 e,
dominates. The model then gives 2495 e at C = 0, 3255 e at 200 pF and 3911 e at 300 pF. The slope near 200 pF is 5.9 e/pF.

**What the computed capacitance changes.** The on-board strip capacitance goes from 121-149 pF (old) to 134-164 pF
(production, nominal), so by 10 to 15 pF. At 5.9 e/pF this adds 60 to 90 e to an ENC of about 3300 e, about 2-3 %
**[computed + literature]**. The connector, the flex and the cable to the FEU add an unknown capacitance on top. We have
no measurement of it.

**What the pedestals say [measured].** The n_TOF pedestal history (`ntof_pedestal_qa`, per-chip residual noise after
common-mode subtraction, from `dylan-cern-site/data/x17-pedestals.json`) contains a natural experiment. Four times during
the campaign, connector 8 of one FEU (chip 7, 64 channels) was electrically disconnected from its chamber. Those inputs
then saw no strip. `pedestal_check.py` compares them with the connected channels in the same clock epoch
(`pedestal_check.txt`):

| DREAM clock (RdClk/WrClk) | disconnected chip | connected chips, chambers A and C | ratio |
|---|---|---|---|
| 4/2 (1-7 July) | 2.55 ADC (Ay, By chip 7) | 3.85 ADC | 1.51 |
| 6/6 (7-23 July) | 2.47 ADC (Ax, By chip 7) | 3.59 ADC | 1.46 |
| 4/6 (after 23 July, the noisy configuration) | 5.75 ADC (Ax, Ay chip 7) | 9.38 ADC | 1.63 |

Three observations follow.

1. The disconnected inputs agree with the DREAM model at C = 0. At the nominal scale of 4096 ADC per 600 fC (914 e per
   ADC) the disconnected chips read 2260-2340 e, against 2495 e from the model. The FEUs with no chamber at all on the
   bench (2026-10-05, same 4/2 clock) read 2.42-2.50 ADC, the same value. So the noise of an input with no strip is
   understood.
2. In the two quiet epochs the connected channels are 1.46 to 1.51 times noisier. If all of that excess is amplifier
   series noise from the input capacitance, the model gives a total input capacitance of 260-280 pF from the ratio (which
   does not depend on the ADC scale), or 205-245 pF from the absolute noise at the nominal scale (110-320 pF if the
   scale is wrong by ±15 %). This total includes the strip, the connector, the flex and the cable.
3. In the noisy epoch the excess of the connected channels is 7.4 ADC in quadrature, against 2.6-2.9 ADC in the quiet
   epochs. A change of the readout clock cannot change the strip capacitance. So part of the residual noise of a
   connected channel depends on the configuration and is not amplifier series noise. We therefore use only the quiet
   epochs, and even there the inferred capacitance is an upper limit for the amplifier part.

**Does this discriminate between 100 µm and 264 µm?** No. The computed on-board capacitance is 121-149 pF for the old
model and 134-164 pF for the production board. Both fit inside the 205-280 pF that the pedestals allow for the whole
input, once an off-board capacitance of 60-140 pF is added. The difference between the two boards, 10-15 pF, is
60-90 e. This is smaller than the 15 % uncertainty of the ADC scale (about 500 e) and smaller than the unknown off-board
capacitance. The pedestals do say one thing. An on-board capacitance 2.5 times the old model, 300-370 pF, would by itself
exceed the 260-280 pF from the gain-free ratio. That naive scaling is therefore disfavoured by the data, as it is by the
calculation. However, it is disfavoured only weakly, since the model parameters of the poster were fitted in the 100 and
200 fC ranges and are extrapolated here to 600 fC.

## What existing data say about cross-talk

We have no measured capacitance and no test-pulse or injection data for these boards. The research notes searched for
both and found none (`measured_values.md`, `detector_tests_mx17.md`). What exists is the waveform analysis of chamber A
(`detector_tests_mx17.md`, `report_coupling/report.html`).

- A derivative-shaped neighbour term, the form that direct coupling takes, is not asked for by the waveforms. A term of
  ±5 % per 60 ns sample raises the χ² by 0.5 to 1.9 %, and the best value is 0 **[measured]**. The production prediction
  of about 2-2.5 % at the peak (up to 4.7 % at the edge of the bracket) is compatible with this, as the old prediction
  was. The 60 ns sampling limits how sharp a transient the fit can see.
- A same-time, same-shape coupling of 3 to 10 % is allowed, and the far neighbour flattens to a floor of about 6 % on X
  near the strip edge **[measured]**. None of the capacitive terms computed here gives a same-time term of that size for a
  centred resistive strip (0.8 % per side). The straddling resistive strip could, but the 31.2 mm beat is not seen in the
  data. This open question is the same as before the stack-up, and the stack-up does not resolve it.
- So the production capacitances, like the old ones, are consistent with all the cross-talk constraints we have. They do
  not explain the 6 % floor.

## Limits

- We have no measurement of any capacitance of the board, and no injection data. Every capacitance here is computed.
- The solver uses a 20 µm grid and a periodic patch. The absolute values are probably 5 to 10 % low from the grid. The
  comparison between stacks is not affected.
- The resistive strips have a 0.78 mm pitch in the patch, against 0.80 mm on the board. The two phases computed
  (aligned and straddling) bound the real ones.
- A floating resistive strip is equipotential along its length in the periodic patch. This is right for the total
  capacitance and the nearest neighbour, but it overstates the coupling between distant row combs.
- The via barrels are modelled as solid. A hollow barrel at one potential has no field inside, so this makes no
  difference.
- The permittivities are datasheet values at 1 GHz with a bracket. The 28 µm prepreg is taken either as pressed or as
  flowing into the pad gaps. Both are inside the bracket.
- The fan-out outside the active area, the connector, the flex and the cable are not modelled. The pedestals suggest
  60-140 pF for them together, but this is an inference from a noise model, not a measurement.
- The DREAM noise parameters are from a poster fit in the 100 and 200 fC ranges, extrapolated to 600 fC. The DREAM input
  impedance (R_in, C_in) is not known, so the direct-coupling pulse is a bracket.
- The pedestal noise of connected channels contains a part that depends on the readout clock and is not amplifier noise.
  The inferred input capacitance is therefore an upper limit for the amplifier part.

## Files

- `cap_stack.py`: the solver. `python cap_stack.py <case> ... --out <json> [--npad 4] [--dx 20]`. The cases are listed
  in `make()`. `legacy_<case>` runs the old cap3d.py geometry.
- `runs/`: the raw run files (Maxwell matrices per case).
- `make_tables.py`: builds `tables.md` and `results.json` from `runs/`.
- `results.json`, `tables.md`: every case, per strip.
- `pulse_coupling.py`, `pulse_coupling.md`: the neighbour pulse from direct coupling.
- `pedestal_check.py`, `pedestal_check.txt`: the pedestal comparison and the DREAM noise model.

## Questions for Stephan and Bertrand

1. (Stephan) What connects the board to the FEU at n_TOF (connector, flex, cable type and length)? Its capacitance per
   channel is the largest unknown in the input capacitance.
2. (Bertrand) Is the EM-370 the D grade, and is there a permittivity at 1-10 MHz for EM-370 and EM-528?
3. (Bertrand) Is the 28 µm of EM-528 over the pads the thickness after pressing?
4. (Stephan) Was a capacitance or a test-pulse response of the strips ever measured on these boards at Saclay?
