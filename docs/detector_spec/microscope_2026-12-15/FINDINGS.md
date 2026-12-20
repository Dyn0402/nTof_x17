# What the Saclay microscope photos tell us about the MX17 boards

Analysis of 2026-12-15 of the 75 microscope photos Stephan gave us that day (inventory and file locations:
`README.md` in this folder). The scripts are in `analysis/`. Their outputs (tables, check plots, figures) are next to
the photos on the laptop and on EOS, in `microscope_2026-12-15/analysis/`.

## Summary

**Adopted 2026-12-16 (Dylan): the resistive strips of chambers A–E are 486 µm wide on a 780 µm pitch, with the gaps over
the pad centres.** Stephan's confirmation of the June screen is no longer awaited. Where the change was applied:
`../RESISTIVE_STRIPS_REWRITE.md`.


- **There are two strip prints, and only the older one has a pitch smaller than the pads.** On the boards of January to
  May 2026 the strips are on a 680 ± 3 µm pitch, clearly smaller than the 780 µm pad pitch. They are about 200 µm wide
  in January and 295 µm wide in April and May.
- **The June 2026 strips are 486 ± 5 µm wide on a 780 ± 3 µm pitch, the same pitch as the pads.** The gaps are 294 µm
  wide, and a pad via lies in the middle of every gap where the vias are visible. This was re-measured on 2026-12-15 with a second,
  independent method, after Dylan objected that the first analysis might have picked up the pads (section 3). On the
  HV bus, where the strips lie on bare copper and there are no pads, the pitch is the same 780 µm.
- **Neither of our earlier values fits either print** (550 µm on 800 µm, and Stephan's 100 µm on 488 µm "tbc").
  *(Corrected 2026-12-16, section 10: 488 µm is the readout pitch of the first M-Cube MultiGen detector, and that it is
  close to the width of the June strips is a coincidence.)*
- **The January to May print is the M-Cube screen** (section 10): the current MultiGen detector has a 683 µm pitch, and
  the cosmic data of the May board beat against the pads at 683.4 ± 0.4 µm. Chambers A, B and E do not show this beat.
- **The bulk pillars measure larger than the 0.6 mm mask.** On the June bulk a pillar measures 0.69 mm across its top cap
  and 1.05 mm across the dark ring around it, and its footprint is 0.75–1.0 mm. The file names carry Stephan's own
  readings: "top 940" and "bot 670" µm. With a 0.75–1.0 mm footprint on the 4.68 mm grid of the Gerber, the pillars
  cover 2.0–3.6 % of the area, against 1.3 % for 0.6 mm. **The model does not use these numbers.** Dylan decided on
  2026-12-16 to take the 0.6 mm Gerber mask at face value, and noted that pillars can come out larger than the mask.
  The measurements here are a stated limit (`../DECISIONS_LEDGER_2026-12-17.md` §3).
- **A cut through a pillar shows the gap.** The pillar is 220–245 µm thick. The mesh is about 130–150 µm from one face
  and about 90 µm from the other. This agrees with two 75 µm layers of photoresist under the mesh and one above it.
- **The mesh pitch agrees with 400 wires per inch.** It is 63.5 µm on the November 2025 test bulk. On the June bulk it
  is 63.2–64.2 µm along one wire direction and 64.6–65.4 µm along the other (`analysis/mesh.py`). This means the June mesh appears to be
  stretched by about 1.5–3 % in one direction.
- **The photos show how a strip loses its HV.** In May the paste on the copper HV bus stops short of the copper step
  in a rounded end, so each strip is connected only along the edge of the step. In June the paste runs over the step at
  full width. This is the failure mode named in the paper, a strip broken "at the step from the copper HV contact".
- **Boards existed at Saclay in September 2025.** Boards "mx17 1" and "MX17 2" were photographed bare (pads under the
  polyimide, no resistive layer) on 4 September 2025. The paper says that the boards were delivered in November 2025.

## 1. When the photos were taken

The microscope writes each photo as a TIF file, and the file modification time is the moment the photo was saved. The
copy to the USB stick kept these times. The folder names that carry a date (`Jan_20_26`, `mx17 8 200126`,
`prod 10 juin`, ...) agree with them in every case. The photos fall in nine sessions.

| date | folder | board | what is photographed |
|---|---|---|---|
| 2025-09-04 | `mx17 1`, `MX17 2` | mx17 1, MX17 2 | bare boards: pads seen through the polyimide, the bottom side, the connector (GFZ) pads, one open via |
| 2025-10-23 | `brossage resist` | "mx2" and test pieces | a plain (unpatterned) resistive layer before and after brushing (Makita brush, foam, brush "k1") |
| 2025-11-07 | `mx17 1` (B1…) | test bulk "B1" | pillars seen through the mesh from above and below, and two cuts through a pillar |
| 2026-01-13 | `brossage resist/test 130126` | test piece | a sanding (ponçage) test on a plain resistive layer, from a start point |
| 2026-01-14 | `mx17 4`, `mx17 7` | mx17 4, mx17 7 | possible spark marks; polyimide washed off the pads; a shiny spot |
| 2026-01-20 | `mx17 8 200126`, `Jan_20_26` | mx17 8; mx17 1, MX17 2 | spikes on a plain resistive layer; narrow resistive strips with drops and breaks |
| 2026-01-21/22/26 | `pcb_2/3/4_jan_21`, `pcb4_jan_22`, `PCB3_jan_26` | pcb 2, 3, 4 | incomplete strips, spark damage, a large resistive spot, strips sanded thinner, strips ending in silver paste, strips joined to a plain area |
| 2026-04-29 | `prod avril 29` | "mx4" | sanded resistive strips |
| 2026-05-06 | `mx17 05 mai` | the 5 May board | strips over pads; six places where the strips meet the HV bus ("rac" = raccord) |
| 2026-06-10 | `prod 10 juin/pcb1` | production board pcb1 | strips, the HV junction ("jonction HT"), strips before and after light sanding |
| 2026-06-11 | `ploted mesh` | a bulked board | a pillar under the mesh, from above and from below |
| 2026-06-18 | `sous mesh` | a bulked board | under the mesh after 10 min of UV exposure; a pillar left on the board |

The names of boards and folders are Stephan's and are not consistent ("mx17 1", "pcb 1", "pcb1"). We cannot tell from
the photos which board became which chamber. The microscope also stores the stage position (X, Y, Z in mm) in each
file. The X and Y positions place the six "rac" photos along one edge of the board, over 54 mm. The Z position is the
focus height. It is only useful between two photos of the same spot with the same objective (section 6).

## 2. Calibration

Each photo stores its pixel size: 3.95, 1.97 or 0.66 µm, one value for each objective. We check the 3.95 µm/px
objective on the readout pads, whose pitch is 780 µm in the Gerbers. Six measurements give 779.7 and 781.5 µm along the
image x axis and 785.8, 786.1, 786.4 and 794.7 µm along the image y axis. The last value is from pads seen blurred
through the strips. The mesh of the November test bulk shows the same difference between the axes (63.6 µm along x,
63.9 µm along y). Therefore the x scale is right to 0.1 %, and a pixel is 0.6 % longer in y than in x, although the
file says the two are equal. We divide lengths along y by 1.006 below. The 1.97 µm/px objective reads about 1.2 % long:
it gives 788 ± 5 µm for the bare pads (`top pixel 4`) and 790 ± 4 µm for the pad vias of a June photo, so we divide its
lengths by 1.012. The 0.66 µm/px objective is not checked.

## 3. The resistive strips

The first analysis averaged each photo along the strips and measured the edges of the brightness profile. Dylan
objected that this could pick up the pads instead of the strips, since by eye the strip pitch is smaller than the pad
pitch. We therefore repeated the measurement with a method that keeps the strips and the pads apart
(`analysis/strip_trace.py`; table `strip_trace.csv`, overlays in `trace/`, figure `fig_strips_vs_pads`).

**Method.** Nothing is averaged along the strips.

1. We trace the foot of each strip row by row, as a contour. The foot is the place where the paste meets the surface
   below. The overlays show that the contours follow the wavy edges of the paste.
2. We fit all the contours of one photo with parallel, equally spaced lines. This gives the pitch and the width at
   the foot. The flat top of a strip is narrower.
3. We locate the pads separately, in the same photo. Each pad is 0.68 mm wide on a 0.78 mm pitch and has one via in
   its centre (Gerber, and the bare boards of section 6). In May the borders of the pads are visible. In January and
   June the vias are visible as discs in the gaps. The ratio of the strip pitch to the pad pitch does not depend on
   the pixel size of the microscope.

**Result 1: the ratio of the two pitches.**

| date | photo | strip pitch / pad pitch | pad centre − middle of the gap, from gap to gap (µm) |
|---|---|---|---|
| 20 Jan | `partial_strip_breaks` | 0.874 ± 0.009 | −46, +53 |
| 6 May | `piste 675 288` | 0.870 ± 0.003 | +113, +214, +315 |
| **10 Jun** | `pcb1/piste` | **0.994 ± 0.008** | −24, −9, −16 (mean of two rows of vias) |
| **10 Jun** | `pcb1/piste avant poncage 2` | **0.996 ± 0.005** | +5, +8 |
| **18 Jun** | `sous mesh/reste pcb` | **1.008 ± 0.011** | −15, −22 |

In January and May the pads move by 100 µm from one gap to the next, as they must for 680 µm strips on 780 µm pads.
In June they do not move. The mean ratio is 0.871 ± 0.003 for January and May and 0.997 ± 0.004 for June. A 685 µm
pitch in June would give 0.878 and is excluded. The old value of 800 µm would give 1.026 and is excluded too.

**Result 2: a June strip pitch where there are no pads.** In `jonction ht` and `jonction ht 2` the strips run over the
copper HV bus. There are no pads and no vias in this place. The strip pitch on the copper is 781.0 µm and 778.1 µm, and
it is 782.2 µm on the polyimide next to it. Therefore the June value does not come from the pads.

**Result 3: the June scale.** The mesh imprint in the pillar of `reste pcb` reads 62.5 and 65.4 µm, against 63.5 µm for
the mesh. If the true pitch were 685 µm, the pixel size would be wrong by 12 % and the mesh would read 72 µm.
The two photos of the copper bus are also 12.56 mm apart according to the microscope stage. Their strip centres are
15 pitches apart, which gives 779.1 µm per pitch from the stage scale. (17 pitches would give 687.5 µm, but the pitch in
the photos themselves excludes this.)

**All photos** (calibrated with section 2; the errors are those of the fit):

| date | photo | pitch (µm) | width at the foot (µm) | gap (µm) |
|---|---|---|---|---|
| 20 Jan | `partial_strip_breaks` | 683.7 ± 1.0 | 204 | 480 |
| 22 Jan | `strip in silver` | 678.3 ± 2.0 | 192 | 487 |
| 29 Apr | `pcb mx4 ponc1`, `ponc3` | 690.6 ± 3.1, 682.0 ± 1.2 | 294, 299 | 396, 383 |
| 6 May | `piste 675 288` | 680.0 ± 1.2 | 294 | 386 |
| 6 May | `piste rac5`, on the copper bus | 678.1 ± 2.0 | 261 | 417 |
| **10 Jun** | `pcb1/piste` | **781.1 ± 1.0** | **481** | **300** |
| **10 Jun** | `jonction ht`, polyimide | **782.2 ± 1.0** | **490** | **293** |
| **10 Jun** | `jonction ht`, `jonction ht 2`, on the copper bus | **781.0 ± 1.0, 778.1 ± 2.6** | 466, 475 | 315, 303 |
| **10 Jun** | `piste avant poncage 2` | **777.9 ± 1.0** | **489** | **289** |
| **10 Jun** | `pocage leger/piste 1` | **776.4 ± 3.0** | **483** | **294** |
| **18 Jun** | `reste pcb` | **781.9 ± 2.0** | **487** | **295** |

We quote 680 ± 3 µm for the January to May pitch, 780 ± 3 µm for the June pitch and 486 ± 5 µm for the June width on the
polyimide. The error on the width covers the spread between photos and the choice of the edge. Stephan's file name
"piste 675 288" is very probably his own reading of the May strips, 675 µm pitch and 288 µm width. It agrees with ours
(680 and 294 µm) to 2 %.

The June strips cover 62 % of the area, against 29 % in January and 43 % in April and May. The middle of each June
strip lies over the border between two pad columns, at the three places on the two boards where the vias are visible.

**Which print is on our chambers?** The photos do not say it directly. The five chambers were bulked between 12 and 24
June, and the June print is on a production board of 10 June and on a bulked board of 18 June. Therefore they very
probably carry the 780 µm print, but this needs Stephan's confirmation.

**A measurement that disagrees.** On 2026-10-22 Dylan photographed the strip pattern on a print film with a ruler. The
pitch was 761 µm ± 1 % (`MX17_Geant/scratchpad/2026-10-21/FOLLOWUP.md` §14). The June photos exclude this value, since it
would give a ratio of 0.975. We do not know whether the film was another version of the pattern or whether the phone photos
have a scale error of 2.5 %.

**What this changes.**
- The old values of 550 µm on 800 µm (`spec.py`, Table 1, Fig. 3 of Paper I v2) match neither print. The value in the
  paper, 100 µm on 488 µm (Stephan, "tbc"), matches neither print either. We propose the reading "488 µm wide strips on
  a 780 µm pitch" to Stephan.
- With the June print there is no beat between the resistive pitch and the readout pitch. With the January to May print
  the pattern repeats every 5.3 mm.
- The number of strips over the 412 mm print is about 528.
- The list of everything to rewrite once Stephan agrees is in `../RESISTIVE_STRIPS_REWRITE.md`.

## 4. The bulk: pillars and mesh

**Added 2026-12-20.** The bulk Gerber is not the mask of chambers A to E (ledger §0c). The tracks show a triangular grid
with a spacing of 4.49 to 4.50 mm. Their effective pillar diameter (1.25 mm for A, 1.27 mm for D) agrees with the
1.25 mm translucent film in the photo from below. The comparisons with the Gerber in this section are superseded.

**Pillar diameter.** We fit circles to the pillar edges (`analysis/circles.py`; overlays in `analysis/circles/`). The
mesh adds scatter of 13–60 µm rms to the edge points, so the diameters are good to roughly ±20 µm.

| date | view | diameter (µm) | Stephan's label |
|---|---|---|---|
| 7 Nov 2025 | test bulk B1, from above | 765 | "B1plot650" |
| 7 Nov 2025 | test bulk B1, from below (1.97 µm/px) | 742 | "B1plotbot650" |
| 11 Jun 2026 | from above, flat top of the cap | 686, 689 | |
| 11 Jun 2026 | from above, outside of the dark ring | 1045, 1047 | "top 940" |
| 11 Jun 2026 | from below, bright rim | 749, 771 | "bot 670" |
| 11 Jun 2026 | from below, outer edge of a translucent skirt | 1252 | |
| 18 Jun 2026 | a pillar left on the board after the mesh was removed | 1019 (ragged edge) | |

The two photos "top" and "top 940" carry the same stage position and show the same pillar. Stephan's labels fall
between our inner and outer edges. They are probably his own readings with the microscope crosshair, on an edge we
cannot identify. Every definition gives a pillar larger than the 0.6 mm in the bulk Gerber and the 0.5 mm in Stephan's
note. A cap that grows from 0.69 mm at the top to about 1.05 mm lower down is consistent with the long (20 min) UV
exposure Stephan described. However, this reading conflicts with Dylan's account (2026-12-16): the top of a pillar can be
larger than the middle and the bottom, because of the UV exposure gradient and the washing in development. Stephan's
labels ("top 940" larger than "bot 670") agree with Dylan. We do not know which edge his labels measure, so the two
readings stand side by side, and the technical note must not mix them. The pillar spacing cannot be measured, since the 2.5 mm field never holds two pillars. The
area covered by pillars is 1.3 % for 0.6 mm pillars on the 4.68 mm grid, 2.1 % for 0.77 mm and 3.6 % for 1.0 mm.

**Pillar height.** Two photos (`B1plotcoupe`, `B1plotcoupe2`, November 2025 test bulk) show a pillar cut through, with
the mesh running through it. Measured perpendicular to the mesh, the pillar is about 220 µm and about 245 µm thick.
The mesh is about 130–150 µm from one face and about 90 µm from the other. This agrees with the design of two 75 µm
layers under the mesh (the 150 µm amplification gap) and one layer above it. We cannot tell which face touched the
board. The cut is also seen at an angle, so these numbers are good to about ±20 µm.

**Mesh pitch.** The mesh period comes from the Fourier transform of the photo. On the November 2025 test bulk it is
63.6 µm in both directions, which is 400 wires per inch (63.5 µm). On the June bulk (four photos of 11 and 18 June) it
is 63.2–64.2 µm along one wire direction and 64.6–65.4 µm along the other (`analysis/mesh.py`). This means the June mesh appears to be
stretched by 1.5–3 % along one direction. At about 12 N/cm each 19 µm wire carries about 270 MPa, which is close to the
yield stress of an annealed austenitic stainless steel such as 316. The grade of our mesh is not known (Dylan: "stainless
I think"). Straightening of the weave or a small plastic stretch could therefore explain it.
This is an interpretation that we have not checked. The wire diameter and the opening are not measurable at these
resolutions (a wire is 5 px wide at 3.95 µm/px).

## 5. The HV contact of the strips

The resistive strips get their HV from a copper bus at their two ends. The six "rac" photos of 6 May and the
"jonction HT" photos of 10 June show this contact. The bright, smooth region is the Ni/Au copper bus (Dylan,
2026-12-16: "the bright regions in all 3 are the bus"). The bus is 30 µm of copper with about 5 µm of Ni and 0.1 µm of
Au (Bertrand's stack-up, which Dylan chose over Stephan's estimate of about 39 µm of copper with 2 µm of Ni). The darker,
scratched region is the polyimide. Stephan's account, relayed by Dylan, is that the 10 µm paste does not run from the
active area onto the top of the copper, but makes contact on the side of the copper step. No side view of the step
exists.

- **6 May** (`fig_hv_junction` a). The paste on the bus ends in a rounded tip just before the copper step. The strip
  on the polyimide starts with a fillet against the step. The two parts therefore touch only along the top edge of the
  step, and a small shrinkage of the paste can open the contact.
- **10 June** (`fig_hv_junction` b, c). The strips run over the step at their full width. At 0.66 µm/px a continuous
  fillet of paste lies along the foot of the step.

This is the mechanism behind the failure mode in the paper: "a resistive strip can break, most often at the step from
the copper HV contact down to the board". The January photo `strip in silver` shows the repair of that time, with the
strips ending in silver paste. None of the June chambers A–E has silver paste (Dylan, 2026-12-16).

## 6. The development boards (September 2025 – January 2026)

- **Readout pads.** Seen through the polyimide, the gap between pads measures 112–140 µm at mid-edge, against
  100 µm in the design. Since the edges are blurred through about 53 µm of insulator, this does not show that the pads
  are smaller than 0.68 mm. The vias appear as round spots of about 0.2 mm. One via in board MX17 2 is open, with a
  hole of 334 µm (`top pixel defaut 2`). (Every pad via is an unfilled, plated barrel: decided by Dylan on 2026-12-17.
  This photo shows one whose hole can be seen from the surface, a defect of that board.)
- **Plain resistive layers** (October 2025 and January 2026). The plain layer is full of pinholes. There are 50–250
  per mm² depending on the objective, mostly below 15 µm, and 8–11 per mm² larger than 20 µm, up to about 60 µm. They
  cover 1–2.5 % of the area (`analysis/pores.py`). Brushing leaves a dense pattern of scratches.
- **Spikes.** Two photos of the same spot on board mx17 8 (20 January, `resist spot A haut` and `bas`, 0.66 µm/px)
  are focused 44 µm apart, on the top and on the bottom of a resistive spot. A spike that high removes almost a third
  of the 150 µm gap. A brush test of October is named "blob h 15 micron". This is the reason for the sanding (ponçage)
  of the resistive layer, which Stephan described.
- **January strips.** The narrow January strips break into drops (`strip_drops`), have partial breaks and necks
  (`partial_strip_breaks`, `more incomplete strips like pcb 1`), and a spark burned across three of them on pcb 3
  (`lightning strike kills strips`). These photos document the reasons the print was changed.

## 7. Candidate figures for the technical note

All the figures are in `analysis/figures/` (PNG and PDF), made by `analysis/make_figures.py` from the original photos,
with only a contrast stretch and a scale bar from the microscope's pixel size.

| figure | what it shows | recommendation |
|---|---|---|
| `fig_production_strips` | (a) one production strip and gap at 1.97 µm/px with the measured widths and a via under the gap; (b) a pillar left on the strips | **best single figure** for the resistive layer and the pillar size |
| `fig_strips_vs_pads` | strips and pads in the same photo, May and June, and the June strips on the bare copper | the evidence for the two pitches |
| `fig_june_compilation` | all 11 June photos that show strips, with the traced feet and the values of the 6 that give a pitch | overview; two boards only |
| `fig_strip_evolution` | January, April and June strips at the same scale | the history in one panel; good for the construction appendix |
| `fig_hv_junction` | the strip-to-bus contact in May and June | illustrates the "broken at the step" failure mode |
| `fig_bulk_pillars` | a pillar from above and from below through the mesh, and a cut through a pillar | the bulk process; panel (c) shows the mesh inside the pillar |
| `fig_readout_pads` | bare pads and vias under the polyimide | optional; the pixel pattern |
| `fig_defects` | drops, breaks, spark damage, a resistive spot, the silver-paste repair, possible spark marks | the failure modes of the development boards |

## 8. What the photos cannot tell us

- The thickness of the strips. The Z position of the focus is not reproducible between objectives (offsets of
  0 to 51 µm on the same spot), and no June photo pairs the top of a strip with the polyimide at the same
  objective. We have no measurement of the strip thickness. Stephan states about 10 µm (relayed by Dylan, 2026-12-16).
- The sheet resistance of the strips. Stephan's production readings are in `../stephan_bulklab_notes_2026-12-08/`.
- Which board became which chamber. The photos show the June print on two boards only. Dylan dropped this question on
  2026-12-16, since there is no way of knowing it. On 2026-12-18 he adopted a map from the resistances and the dates
  (`../board_matching_2026-12-17/`); the photos still do not test it.
- The pillar spacing, and the wire diameter and opening of the mesh.

## 9. Questions for Stephan that these results raise

1. Are the production strips 488 µm wide on a 780 µm pitch, and do chambers A–E all carry this print? Our measurement
   gives 486 ± 5 µm on 780 ± 3 µm for the two June boards.
2. The strips of January to May are on a 680 µm pitch (his file name says 675). Was that the TomoMu screen, and was the 780 µm screen made new
   for the production?
3. Pillars: what do "top 940" and "bot 670" measure? We find 0.69 mm (top of the cap) to 1.05 mm, and 0.75–0.77 mm
   from below. *(Still open on 2026-12-17. The model uses the 0.6 mm mask, by Dylan's decision.)*
4. Were boards mx17 1 and MX17 2 (photographed 4 September 2025) from the production of eight, or earlier prototypes?

## 10. Stephan's answer of 2026-12-16, and which screen made which print

Stephan answered the question on the 780 µm pitch by email on 2026-12-16. In short, he first tried a screen that came
inverted, with the openings where the ink should have been blocked. Its pitch was good, but the strips were too thin and
some could be lost. He then used the M-Cube screen, which has larger strips on another pitch.

**What is established.**

- **The M-Cube screen has a 683 µm pitch, so it made the January to May print.** The M-Cube (TomoMu) detectors are the
  MultiGen series. D. Attié's table (CERN, October 2023, indico 1273685, slide 12) gives 488 µm for v1 (2014), 482 µm for
  v2 and v3, and 683 µm for v4 (732 strips, 2019). Our January to May photos give 680 ± 3 µm, and Stephan's own file
  name of 6 May says 675.
- **All the January photos carry this pitch.** Six photos that section 3 did not measure give 679–695 µm (quick
  autocorrelation). No photo shows thin strips on a 780 µm pitch.
- **The cosmic data of the May board show the same pitch** (`analysis/strip_beat.py`). Strips on 683 µm shift against the
  780 µm pads by one full period every 7.0 pad columns. In the X view of the board bulked on 5 May, the charge share of the
  neighbouring strips repeats with an amplitude of 0.089 at a pitch of 683.4 ± 0.4 µm (p < 0.001 in the band fixed
  beforehand, 0.003 over all frequencies). The Y view, which runs along the strips, shows nothing (0.029, p = 0.67).
- **Chambers A, B and E do not carry that print.** The same search finds 0.010 on A, 0.020 on B and 0.049 on E, all
  consistent with noise. A beat as large as the one in May would give so little with a probability below 0.001 on A and B
  and 0.002 on E. For C it is 0.03, which is weak evidence. D has too few columns to say anything.
- **Stephan's old "100 µm on 488 µm" is the M-Cube v1 readout**, not our strips: 488 µm is the v1 pitch, and 100 µm is the
  width of the Y readout strips of that series.

**What this means for the email.** "Good pitch" is the pitch of the pads, 780 µm, and "another pitch" is 683 µm. The
email therefore describes the winter: our own screen came inverted, its strips were too thin, and he changed to the
M-Cube screen. This agrees with his note of November (the screen came with the wrong pattern, and the TomoMu screen was
used instead). The reverse of the June pattern would be 780 − 486 = 294 µm strips, which is thinner, as he says.

**What the email does not explain.** The June boards have 486 µm strips on 780 µm, which is neither of his two cases. The
simplest explanation is a third screen, our own pattern with the right polarity, made before the printing of 8–10 June.
We have no document that says so. If he means that the five chambers carry the M-Cube print, the two June boards in the
photos and the data of A, B and E contradict it. "Larger strip" also fits only partly: the M-Cube print is 200 µm wide in
January and 294 µm in April and May.

**Limits.** The absence of a beat shows that the pitch is not 683 µm with a May-like contrast. Wider strips could
give a weaker beat. 0.1414 per column is also close to 9/64 = 0.1406, a harmonic of the 64-channel chips. The other chip
harmonics (at most 0.047) and the empty Y view argue against an electronics effect, but do not exclude it.

**The resistance probe** covers several strips, so its reading has to be corrected for the coverage of 0.62. Stephan's
photos of the probe came the same day, and the paste values are in
`../stephan_bulklab_notes_2026-12-08/TRANSCRIPTION.md` ("The probe, and the paste values").

**One question is enough to close it:** was a new screen, with 486 µm strips on 780 µm, used for the boards of 8–10 June?

**Closed by decision on 2026-12-16.** Dylan adopted 486 on 780 µm for chambers A–E without waiting for the answer. The evidence
is the two June boards of the photos and the absent 683 µm beat on A, B and E. The question stays open for the record only.
