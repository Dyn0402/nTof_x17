# Saclay microscope photos of the MX17 boards, and the Saclay X0 sheet (from Stephan, 2026-12-15)

On 2026-12-15 Stephan and Dylan copied two things onto a USB stick for Paper I (Section 3, construction):

1. **`image mx17 mitu 1226/`**: 75 TIF photos (640 × 480, 8-bit grey) taken with the Saclay measuring microscope
   ("mitu", probably Mitutoyo [?]). They show the MX17 readout boards, the resistive layer and the bulk, from
   Sept 2025 to June 2026.
2. **`Etude_X0_detecteur_barrel_sept2015 EIC structure.xlsx`**: the Saclay material-budget (x/X0) workbook for the
   CLAS12 barrel Micromegas (J. Giraud 2012, values consolidated at the meeting of 4 Sept 2015). It is not about
   MX17. It is the layer-by-layer template (drift, mesh, Pyralux, resist, PCB, coverlay, gas, with opacity factors
   for mesh and strips) that we can follow to build the MX17 material budget.

The files are too large for git. They are kept here:

| where | path |
|---|---|
| EOS (master copy) | `/eos/experiment/ntof/data/x17/mx17_construction/microscope_2026-12-15/` and `.../x0_study/` |
| laptop | `/media/dylan/data/x17/mx17_construction/` (same layout) |

The photos keep their original folder and file names. `SHA256SUMS.txt` lists them, and the copies on both disks were
checked against it. `Thumbs.db` was left out.

## What the microscope stored in each file

The microscope writes private TIFF tags. We read them as follows. The pixel size agrees with the 0.78 mm pixel pitch
seen in `mx17 1/pixel.tif`.

| tag | meaning |
|---|---|
| 42001, 42002, 42003 | stage X, Y, Z in mm. Z is the focus height, so a Z difference between two images of the same spot is a height difference [?: to check against a known step]. |
| 42012, 42013 | pixel size in mm. Three values appear, one per objective: 3.95 µm (2.5 × 1.9 mm field), 1.97 µm and 0.66 µm (0.42 × 0.32 mm field). |
| 42021–42023 | illumination settings (not used) |

`make_index.py` (this folder) reads the tags and writes, next to the photos, `metadata.csv`, `previews/*.png` (contrast
stretched, with a scale bar) and `index.html` (a contact sheet by folder). Run it again with the data folder as its
argument.

## The folders (names as Stephan gave them; translation and reading are ours [?])

| folder | dates | what it seems to show |
|---|---|---|
| `mx17 1` | Sep 2025, Nov 2025, Jan 2026 | first board: pixel pattern top and bottom, GFZ contact, bulk pillars at 650 (`B1plot…`), a cut section (`coupe`, Z ≈ 23.5 mm); 20 Jan: object in the resistive strips, strip drops |
| `MX17 2` | Sep 2025, Jan 2026 | pixel pattern and defects; 20 Jan: partial strip breaks |
| `brossage resist/` | Oct 2025, 13 Jan 2026 | brushing the resistive layer (Makita brush, foam, a 15 µm blob); `test 130126`: brushing / sanding (`ponce`) test from a start point |
| `mx17 4`, `mx17 7` | 14 Jan 2026 | a possible spark mark; Kapton washed off, a shiny spot |
| `mx17 8 200126` | 20 Jan 2026 | resistive spots A and B, holes, after 5000 (cycles?) |
| `pcb_2/3/4_jan_21`, `pcb4_jan_22`, `PCB3_jan_26` | 21–26 Jan 2026 | incomplete strips, a "lightning strike" that killed strips, a large resistive spot, strips in silver paste, strips thinner after sanding, strips joined to plain resist |
| `prod avril 29` | 29 Apr 2026 | production board "mx4", sanded (`ponc`) |
| `mx17 05 mai` | 6 May 2026 | strip (`piste`) at 675/288 and its connection points (`rac1–6`): the 5 May board without silver paste |
| `prod 10 juin/pcb1` | 10 Jun 2026 | HV junction (`jonction ht`), strips before sanding and after light sanding |
| `ploted mesh` | 11 Jun 2026 | mesh over bulk pillars (`plot`), top and bottom |
| `sous mesh` | 18 Jun 2026 | under the mesh: photoresist after 10 min UV exposure (`insol`), PCB remainder |

The other files on the stick were older copies of Dylan's own material (MPGD26 figures, DREAM configurations, Gerbers,
the 27 Jan 2026 bench run) or personal documents, and were not filed here.

## Analysis (2026-12-15)

`FINDINGS.md` has the results: the dates of the photos, the pitch and width of the resistive strips over time, the
pillar size and height, the mesh pitch, the HV contact of the strips, and the candidate figures for the technical note.
The scripts are in `analysis/` (`mlib.py` shared helpers, `strip_trace.py` strip pitch and width against the pads of the same photo, `measure.py` the
bare pads and the first, superseded strip measurement, `circles.py` pillars and vias,
`pores.py` pinholes, `make_figures.py` figures, `diag.py` profile plots used to mark the edges). They read the photos
from `$X17_CONSTRUCTION` (default: the laptop data disk) and write to its `analysis/` folder, which is also on EOS.
