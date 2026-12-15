# What the Saclay microscope photos tell us about the MX17 boards

Analysis of 2026-12-15 of the 75 microscope photos Stephan gave us that day (inventory and file locations:
`README.md` in this folder). The scripts are in `analysis/`. Their outputs (tables, check plots, figures) are next to
the photos on the laptop and on EOS, in `microscope_2026-12-15/analysis/`.

## Summary

**⚠ DISPUTED (Dylan, 2026-12-15, after this was written): the June strip pitch below is very probably wrong.** By eye, the resistive-strip pitch is smaller than the pad pitch in the photos, so the strips cannot be on the 780 µm pad pitch. Treat every June pitch/width number and the "gaps over the via columns" check in this file as unverified until it is redone. The Jan–May 685 µm numbers, the pillars, the mesh and the HV contact are not affected by this objection, but they were made with the same method and calibration. Hand-off and the list of possible failure points: `HANDOFF.md` (repo root), section "MX17 microscope photos".

- **The production resistive strips are about 490 µm wide on a 780 µm pitch.** Three photos from June 2026 (board
  "pcb1" on 10 June and a bulked board on 18 June) give a pitch of 782–787 µm and a strip width of 486–495 µm at the
  foot of the strip, with gaps of 293–296 µm. The pitch is the readout-pad pitch (780 µm) within 1 %. Neither our old
  table (550 µm on 800 µm) nor Stephan's note (100 µm on 488 µm) is right. However, Stephan's 488 µm agrees with the
  measured strip **width**. It is likely that his note mixed up the width and the pitch.
- **The strip screen changed between May and June 2026.** From January to early May the strips sit on a 685 ± 5 µm
  pitch, which is not the pad pitch. They are about 195 µm wide in January and about 290 µm wide in April and May.
- **The bulk pillars are larger than the 0.6 mm mask.** On the June bulk a pillar measures 0.69 mm across its top cap
  and 1.05 mm across the dark ring around it, and its footprint is 0.75–1.0 mm. The file names carry Stephan's own
  readings: "top 940" and "bot 670" µm. With a 0.75–1.0 mm footprint on the 4.68 mm grid of the Gerber, the pillars
  cover 2.0–3.6 % of the area, against 1.3 % for 0.6 mm.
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
file says the two are equal. We divide lengths along y by 1.006 below. The 1.97 and 0.66 µm/px objectives are not
checked independently.

## 3. The resistive strips

**⚠ DISPUTED (Dylan, 2026-12-15, after this was written): the June strip pitch below is very probably wrong.** By eye, the resistive-strip pitch is smaller than the pad pitch in the photos, so the strips cannot be on the 780 µm pad pitch. Treat every June pitch/width number and the "gaps over the via columns" check in this file as unverified until it is redone. The Jan–May 685 µm numbers, the pillars, the mesh and the HV contact are not affected by this objection, but they were made with the same method and calibration. Hand-off and the list of possible failure points: `HANDOFF.md` (repo root), section "MX17 microscope photos".

**Method.** We rotate each photo so that the strips are vertical, average along the strips, and find the two feet of
each strip. A foot is the place where the paste meets the flat polyimide, and it is the sharpest edge in the
profile. Each foot was first marked by eye and then moved to the largest gradient within ±20 µm (`analysis/measure.py`;
check plots in `analysis/measure/`). The strip width is therefore the width at the foot, including the sloped flanks.
The flat top of a strip is narrower. The pitch is a straight-line fit of the foot positions against the strip number.

**Results** (along-y values divided by 1.006; the error is that of the fit):

| date | photo | pitch (µm) | strip width (µm) | gap (µm) |
|---|---|---|---|---|
| 20 Jan | `MX17 2/Jan_20_26/partial_strip_breaks` | 684.2 ± 0.9 | 204 | 480 |
| 21 Jan | `pcb_2_jan_21/more incomplete strips` | 693 ± 5 | 187 (beaded) | 506 |
| 22 Jan | `pcb4_jan_22/thinner_strips_after_sanding` | 678 ± 5 | 192 | 486 |
| 22 Jan | `pcb4_jan_22/strip in silver` | 679 ± 1 | 191 | 488 |
| 29 Apr | `prod avril 29/pcb mx4 ponc1, ponc3, ponc` | 690.6, 681.1, 692.0 | 292, 295, 287 | 386–405 |
| 6 May | `mx17 05 mai/piste 675 288` | 682.5 ± 0.5 | 295 | 387 |
| 6 May | `mx17 05 mai/piste rac1, rac5, rac6` | 682, 680, 685 | 290, 294, 279 | 386–406 |
| **10 Jun** | `prod 10 juin/pcb1/piste` | **782.1 ± 0.6** | **486** | **296** |
| **10 Jun** | `prod 10 juin/pcb1/piste avant poncage 2` (1.97 µm/px) | **786.6 ± 2.8** | **492** | **294** |
| **18 Jun** | `sous mesh/reste pcb` | **786.6 ± 2.0** | **495** | **291** |

Two strip patterns appear. From January to May the pitch is 685 ± 5 µm. In June it is 782–787 µm, which is the
780 µm pad pitch within the calibration and fit errors. A second check needs no calibration at all. In the two June
photos that show the vias of the pads, each gap between strips sits over a column of vias, 6–38 µm from the middle of
the gap, with no drift from one gap to the next. Therefore the June strips have the pad pitch to about 2 %, and at the
places photographed each strip lies over the boundary between two pad columns. In the January and May photos that
show pads (`strip in silver`, `piste 675 288`), the strips visibly drift across the pads, as a 685 µm pitch over
780 µm pads should.

The width also changed. The January strips are about 195 µm wide and break up into drops and beads in many places
(`fig_defects`). The April and May strips are about 290 µm wide and straight. The June strips are about 490 µm wide.
The June strips cover 62 % of the area, against 28 % in January and 42 % in April and May. Since the five chambers
were bulked between 12 and 24 June, they very probably carry the June strips. Only two June boards are in the photos,
however, so this needs Stephan's confirmation.

**What this changes.**
- The old values of 550 µm on 800 µm (`spec.py`, Table 1, Fig. 3 of Paper I v2) are wrong in both numbers. The pitch
  is 780 µm, and there is no beat between the resistive pitch and the readout pitch.
- The value in the paper, 100 µm on 488 µm (Stephan, "tbc"), is wrong too. However, 488 µm agrees with the measured
  June width (486–495 µm). A 488 µm strip on a 780 µm pitch leaves a 292 µm gap, which also agrees with the measured
  gap (291–296 µm). We therefore propose the reading "488 µm wide strips on a 780 µm pitch" to Stephan.
- The number of strips over the 412 mm print is about 528, not 515.

## 4. The bulk: pillars and mesh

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
exposure Stephan described. The pillar spacing cannot be measured, since the 2.5 mm field never holds two pillars. The
area covered by pillars is 1.3 % for 0.6 mm pillars on the 4.68 mm grid, 2.1 % for 0.77 mm and 3.6 % for 1.0 mm.

**Pillar height.** Two photos (`B1plotcoupe`, `B1plotcoupe2`, November 2025 test bulk) show a pillar cut through, with
the mesh running through it. Measured perpendicular to the mesh, the pillar is about 220 µm and about 245 µm thick.
The mesh is about 130–150 µm from one face and about 90 µm from the other. This agrees with the design of two 75 µm
layers under the mesh (the 150 µm amplification gap) and one layer above it. We cannot tell which face touched the
board. The cut is also seen at an angle, so these numbers are good to about ±20 µm.

**Mesh pitch.** The mesh period comes from the Fourier transform of the photo. On the November 2025 test bulk it is
63.6 µm in both directions, which is 400 wires per inch (63.5 µm). On the June bulk (four photos of 11 and 18 June) it
is 63.2–64.2 µm along one wire direction and 64.6–65.4 µm along the other (`analysis/mesh.py`). This means the June mesh appears to be
stretched by 1.5–3 % along one direction. At 12 N/cm each 19 µm wire carries about 270 MPa, which is close to the
yield stress of annealed 316 steel. Straightening of the weave or a small plastic stretch could therefore explain it.
This is an interpretation that we have not checked. The wire diameter and the opening are not measurable at these
resolutions (a wire is 5 px wide at 3.95 µm/px).

## 5. The HV contact of the strips

The resistive strips get their HV from a copper bus at their two ends. The six "rac" photos of 6 May and the
"jonction HT" photos of 10 June show this contact. The bright, smooth region is very probably the Ni/Au copper bus,
judging from the folder names and from its surface. The darker, scratched region is the polyimide.

- **6 May** (`fig_hv_junction` a). The paste on the bus ends in a rounded tip just before the copper step. The strip
  on the polyimide starts with a fillet against the step. The two parts therefore touch only along the top edge of the
  step, and a small shrinkage of the paste can open the contact.
- **10 June** (`fig_hv_junction` b, c). The strips run over the step at their full width. At 0.66 µm/px a continuous
  fillet of paste lies along the foot of the step.

This is the mechanism behind the failure mode in the paper: "a resistive strip can break, most often at the step from
the copper HV contact down to the board". The January photo `strip in silver` shows the repair of that time, with the
strips ending in silver paste.

## 6. The development boards (September 2025 – January 2026)

- **Readout pads.** Seen through the polyimide, the gap between pads measures 112–140 µm at mid-edge, against
  100 µm in the design. Since the edges are blurred through about 53 µm of insulator, this does not show that the pads
  are smaller than 0.68 mm. The vias appear as round spots of about 0.2 mm. One via in board MX17 2 is open, with a
  hole of 334 µm (`top pixel defaut 2`).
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
| `fig_strip_evolution` | January, April and June strips at the same scale | the history in one panel; good for the construction appendix |
| `fig_hv_junction` | the strip-to-bus contact in May and June | illustrates the "broken at the step" failure mode |
| `fig_bulk_pillars` | a pillar from above and from below through the mesh, and a cut through a pillar | the bulk process; panel (c) shows the mesh inside the pillar |
| `fig_readout_pads` | bare pads and vias under the polyimide | optional; the pixel pattern |
| `fig_defects` | drops, breaks, spark damage, a resistive spot, the silver-paste repair, possible spark marks | the failure modes of the development boards |

## 8. What the photos cannot tell us

- The thickness of the strips. The Z position of the focus is not reproducible between objectives (offsets of
  0 to 51 µm on the same spot), and no June photo pairs the top of a strip with the polyimide at the same
  objective. We have no measurement of the strip thickness.
- The sheet resistance of the strips.
- Which board became which chamber. The photos show the June print on two boards only.
- The pillar spacing, and the wire diameter and opening of the mesh.

## 9. Questions for Stephan that these results raise

1. Are the production strips 488 µm wide on a 780 µm pitch? Our measurement gives 486–495 µm on 782–787 µm.
2. The strips of January to May are on a 685 µm pitch. Was that the TomoMu screen, and was the 780 µm screen made new
   for the production?
3. Pillars: what do "top 940" and "bot 670" measure? We find 0.69 mm (top of the cap) to 1.05 mm, and 0.75–0.77 mm
   from below.
4. Were boards mx17 1 and MX17 2 (photographed 4 September 2025) from the production of eight, or earlier prototypes?
