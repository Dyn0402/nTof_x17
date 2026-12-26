# EAR2 from open literature and the public web

Collected 2026-12-26. L is the height above the spallation-target centre. In our frame y = (L − 19.5 m) × 1000 mm.
Local copies are in `/home/dylan/x17/ntof_photos/web_docs/` (called `W/` below), page pictures in `W/fig/`.
"Read off" means that I measured pixels on a published figure. All other values are printed in the source.

## Sources

| key | document | URL | local file |
|---|---|---|---|
| Weiss15 | Weiss et al., NIM A 799 (2015) 90, author copy (page numbers are of this copy) | https://uhra.herts.ac.uk/id/eprint/4987/1/EAR2BeamLine.pdf | `W/weiss2015_nima799.pdf` |
| INTC13 | Chiaveri, INTC meeting October 2013 (design drawings) | https://indico.cern.ch/event/276082/contributions/625038/attachments/500798/691731/INTCOctober2013_f.pdf | `W/intc_oct2013.pdf` |
| INTC14 | Chiaveri, INTC meeting November 2014 (photos as installed) | https://indico.cern.ch/event/348358/contributions/817777/attachments/687501/944220/INTCNov2014_F.pdf | `W/intc_nov2014.pdf` |
| Vlach18 | Vlachoudis, n_TOF Winter School 2018 (FLUKA geometry and background maps) | https://indico.cern.ch/event/677259/contributions/2815150/attachments/1585765/2507230/Vassilis_Zermatt2018.pdf | `W/vlachoudis_zermatt2018.pdf` |
| ADD1 | Lerendegui-Marco, INTC-P-587-ADD-1, 31 May 2023 | https://indico.cern.ch/event/1283290/ | `W/lerendegui_P587ADD1_may2023.pdf` |
| ADD2 | Bacak, INTC-P-587-ADD-2, 11 Nov 2025 | https://indico.cern.ch/event/1598097/contributions/6735570/attachments/3150600/5637936/INTC-P-587-ADD-2_MB.pdf | `W/bacak_P587ADD2_nov2025.pdf` |
| Tanaka25 | Tanaka, CERN summer student report, Aug 2025 | https://repository.cern/records/e5jsn-ytc61 | `W/tanaka2025_summer_report.pdf` |
| SBR22 | Alcayne, Bacak et al., n_TOF collaboration meeting, 14 Dec 2022 | https://indico.cern.ch/event/1168514/contributions/5152798/attachments/2566095/4424000/20221214_SBRstudy_MB.pdf | `W/alcayne_sbr_dec2022.pdf` |
| sTED22 | Alcayne, same meeting | https://indico.cern.ch/event/1168514/contributions/5152807/attachments/2566900/4425552/22_12_sTED_v02.pdf | `W/sted_dec2022.pdf` |
| Pavon25 | Pavón-Rodríguez et al., EPJ A 61 (2025) 277 | https://arxiv.org/pdf/2505.00042 | `W/ear2_char_2025_arxiv2505.00042.pdf` |
| Imaging19 | Mingrone et al., imaging station | https://arxiv.org/pdf/1905.00491 | `W/imaging_1905.00491.pdf` |
| Ler16 | Lerendegui-Marco et al., EPJ A 52 (2016) 100 | https://grupo.us.es/ntof/images/pdf/epja103437-offprints.pdf | `W/lerendegui2016_epja52.pdf` |
| Sab17 | Sabaté-Gilarte et al., EPJ A 53 (2017) 210 | https://uhra.herts.ac.uk/id/eprint/6733/1/epja104154.pdf | `W/sabate2017_epja53.pdf` |
| NMX25 | NMX detector test at EAR2 | https://arxiv.org/pdf/2507.20756 | `W/nmx_2507.20756.pdf` |
| Rev26 | Review of direct capture experiments, 2026 | https://arxiv.org/pdf/2603.13540 | `W/review_2603.13540.pdf` |
| Rev23 | Highlights of (n,γ) at n_TOF | https://arxiv.org/pdf/2310.15714 | `W/highlights_2310.15714.pdf` |
| INTC26 | n_TOF status, 81st INTC, 11 Feb 2026 | https://indico.cern.ch/event/1621104/ | `W/ntof_intc_2026_02.pdf` |
| Bull14 | CERN Bulletin 34/2014 | https://repository.cern/records/k1151-kpj08 | not saved |
| Prop11 | CERN-INTC-2011-032 / INTC-O-013 | https://cds.cern.ch/record/1357914/files/INTC-O-013.pdf | **not opened, search extract only** |
| Aerial | swisstopo SWISSIMAGE (public WMS); OpenStreetMap way 29245487 | https://wms.geo.admin.ch | `W/osm/`, `W/fig/bldg380_*` |

## Table

### Room and building
| quantity | value | source |
|---|---|---|
| Bunker inside, plan | **6000 mm (N–S) × 6800 mm (E–W), 40.80 m²** | INTC13 p9, printed on the drawing |
| Wall towards the lab (south) | 1200 mm concrete | INTC13 p9, printed |
| Other three walls | 500 mm concrete, with about 130 mm of outer cladding | INTC13 p9, read off (513, 517, 504 mm). Vlach18 p74 also gives 50 cm. Prop11: "minimum thickness of 50 cm" |
| Beam axis to the inner wall faces | **north 2.20, south 3.81, west 2.39, east 4.41 m** (±0.1 m) | INTC13 p9, read off. The drawing is stretched, so I used 11.93 mm/px along N–S and 12.93 mm/px along E–W. The 1200 and 1700 mm dimensions check these scales |
| Same, from the FLUKA picture | north 2.2, south 3.8, west 2.5, east 4.3 m | Vlach18 p74, read off, ±0.1 m |
| Floor level / ceiling level | L = 18.16 m / 23.66 m, inside height 5.50 m | Weiss15 p6. See contradiction 1 |
| Roof thickness | 0.80 m | Vlach18 p74, read off (23.90 to 24.70 m) |
| Floor slab thickness | about 0.41 m | Vlach18 p74, read off, ±0.05 m |
| Doorway | 1700 mm wide, at the east end of the south wall, z about +2.56 to +4.25 m. Height not given | INTC13 p9 |
| Access door | motorised concrete shielding block, **19 t**, on rails, interlocked with the beam. No maze | INTC13 p9–10. Plan size 1.24 × 2.39 m read off |
| Rooms south of the bunker | Class A lab with hood and 6 control racks, then airlock 13.49 m² and changing room 13.49 m² | INTC13 p9–10 |
| Crane | 5 t bridge crane inside the bunker | INTC13 p23 |
| Detector support | pillar frame, max 1.5 × 1.5 × 3.8 m, 200 kg per layer | INTC13 p23 |
| Reserve behind the cable trays | "100 mm behind all cables trays for Borated PE" (2013 design). Whether B-PE was ever mounted is not stated | INTC13 p23 |
| Service holes in the walls | Ø 200 mm | INTC13 p23 |
| Building | 380, over the TT2A tunnel and partly over the ISR building, on pillars that stand on the tunnel concrete | Bull14; INTC13 p4 |

### Orientation
| quantity | value | source |
|---|---|---|
| Building axis | long side N–S, turned by 1 to 2° (clockwise from true north) | OpenStreetMap outline (1.1°), aerial photo |
| Bunker is at the **north** end, the lab and the doors are to the south | the dump box is visible on the north roof, in its west half | Aerial, `W/fig/bldg380_swissimage_24m_northup.png` |
| Check of the plan against the photo | dump centre to the outer edges: west 3.1, east 5.1, north 3.0 m. The plan predicts 3.0, 5.0, 2.8 m | Aerial + INTC13 p9 |
| Plan drawing (INTC13 p9) | drawing right = south, drawing up = east. So arm B faces the 1.2 m wall and the lab | derived from the two lines above |
| EAR1 beam line | leaves on the side of the 1.2 m wall, so roughly south | inferred from Vlach18 p74. The cut plane is not stated, so this gives no exact angle |

### Beam line, from the target up
| quantity | value | source |
|---|---|---|
| Axis of the vertical pipe | 49 mm downstream and 100 mm to the right of the target centre | Weiss15 p3 |
| Shaft from gallery roof (12.6 m) to ground | new concrete shaft, inner Ø 800 mm | Weiss15 p2 |
| 1st collimator | L 7.4–8.4 m, Fe, inner Ø 200 mm | Weiss15 p3 |
| First vacuum pipe | inner Ø 317 mm | Weiss15 p3 |
| Magnet | L 10.4 m, SmCo permanent dipole, 0.253 T, 0.287 T m, gap 340 mm, about 2 t | Weiss15 p5, INTC13 p12 |
| Filter station | L 11.4 m, 8 slots, 215 × 215 mm² (Mo+W+Co, Ag, Bi 50, Cd, Al 30, Al 80, Pb 20, Pb 10 mm) | Weiss15 p6, Table 3 |
| 2nd collimator, small | L 15.04–18.04 m, 2 m steel + 1 m B-PE (5 %), last 0.4 m with a B₄C core, bore 70 → 21.8 mm in 18 steps | Weiss15 p4, Table 2; INTC14 p17 |
| 2nd collimator, big | 3 m, bore 96.8 → 60 mm, no B₄C insert | Imaging19 p3–4; Pavon25 p4 |
| Vessel of the 2nd collimator | outer Ø 680 mm, its exit 120 mm below the floor | Weiss15 p3 |
| Fill between vessel and shaft | 4 t of stainless steel balls, Ø 4.8 mm. Below: concrete ring, inner Ø 480 mm, 1.5 m long | Weiss15 p4 |

### Material in the hall near the beam
| quantity | value | source |
|---|---|---|
| Li-PE on the floor | plates **100 mm** thick around the pipe, covering the shaft | Weiss15 p4; ADD1 p11; ADD2 p11 |
| Li-PE disc radius | 490 mm, with a radial slot for the vacuum line | Tanaka25 p3–4 |
| Li-PE top above the floor | about 35 mm | ADD2 p13, read off a sketch, rough |
| Pb inside the vacuum pipe | 0.12 m at the collimator exit and 0.45 m above the valve, top 0.65 m above the floor. The valve section has none | Weiss15 p4, Fig 4 |
| Pb stack outer Ø | about 160 mm | ADD2 p13, read off |
| Pb is used only with the small collimator | | Pavon25 p4 |
| Beam-monitor (SiMon) chamber, top flange | about 0.9 m above the floor (read off) or L = 18.87 m (19.525 − 0.655) | ADD2 p13; SBR22 p4 |
| Usual sample height | 1.6 m above the floor (2015); L = 19.525 m (2022) | Weiss15 p6; SBR22 p4 |
| Nominal beam at the sample | FWHM 21 mm (2015), 30 mm at 19.95 m with target 3 | Weiss15 p7; Pavon25 |
| **Loose PE in the hall in 2023** | black non-borated PE sheets, 100 mm, plus white 1.5 % boron PE, 100 mm, stacked on the Li-PE for tests | ADD2 p11 (photos) |
| Pb bricks | "irradiated at n_TOF 2nd collimator + wrapped in plastic", available for use in the hall | ADD1 p12 |
| **Shield requested for 2026** | 10, 20, 30, 40 cm of 5 % BPE bricks or layers on the Li-PE, topped with 4 cm Pb | ADD2 p13–14. Request only |

### Dump
| quantity | value | source |
|---|---|---|
| Position | on the roof, L = 24.73 m. The beam enters 6.6 m above the floor | Weiss15 p3, p8 |
| Core | B-PE 400 × 400 × 400 mm, entrance hole Ø 340 mm, 250 mm deep | Weiss15 p5 |
| Iron | 1600 × 1600 × 1600 mm outside | Weiss15 p5 |
| Concrete | 3200 × 3200 × 2400 mm outside | Weiss15 p5 |
| Inside the last pipe (removable, 1 m) | 50 mm Pb disc below the last window. Below it 0.95 m of B-PE, inner Ø 200 mm, with B₄C cylinders of inner Ø 150 mm | Weiss15 p4–5; photos INTC14 p18 |

### Background in the hall
| result | source |
|---|---|
| Without shielding in the hall: 30 % from the dump, 35 % directly from the collimator exit, **35 % scattered back from the walls**. Energy deposit in C₆D₆ 1.5 m above the floor, FLUKA | Weiss15 p8 |
| Map of the energy deposit for 200 eV–20 keV: a cone above the collimator exit and a spot at the dump entrance. The hall is flat within a factor of about 10 | Vlach18 p74 |
| Neutrons and photons leave the collimator region outside the main beam and enter the hall through the pipe walls | Vlach18 p75; ADD2 p10 |
| Neutron background outside the beam is 4–5 orders of magnitude below the peak | Weiss15 p7 |
| The Li-PE on the floor lowers the capture background by 20–30 % | ADD1 p6; Rev23 |
| Adding 10 cm PE, or PE + 1.5 % BPE, **raises** the detector background at about 1 eV–10 keV, through the 2.2 MeV and 478 keV capture gammas | ADD2 p12 |
| FLUKA: 20 cm more PE or BPE raises the gamma fluence at r < 30 cm and lowers it to about 80 % at r > 30 cm. Li-PE lowers it everywhere, to about 70 % outside | Tanaka25 p6–9 |
| Better neutron shielding after the 2nd collimator reduced the background by 1.45 | Rev26 p13 |
| Empty background against radius (5, 15, 30, 100, 200 cm) and height (±72 cm): only the thermal bump depends clearly on radius, and the point nearest the floor is highest in the keV region | sTED22 p29–31 |

### After 2026
A new shielding system for EAR2 is being designed for after LS3 (Rev26 p13). The LS3 list of February 2026 has no
EAR2 hall shielding item (INTC26 p12). Beam to the facility was planned to end on 31 August 2026 (INTC26 p2).

## Contradictions between sources

1. **Floor level: 18.16 m or about 18.41 m.** Weiss15 gives the floor at 18.16 m and the ceiling at 23.66 m. The axis of
   the published FLUKA map (Vlach18 p74) puts them at about 18.41 and 23.90 m. The inside height is the same, so the
   whole hall is shifted by 0.25 m. The dump level agrees (24.73 and 24.70 m).
   - Weiss15 disagrees with itself: the collimator ends at 18.04 m in Tables 1 and 2, but at 18.4 m in the text on p3–4.
     Vlach18 p71 uses 18.3 m. Ler16 uses 18.05 m.
   - NMX25 places a detector at 1.17 m above the floor and at "about 19.4 m", so its floor is at 18.23 m. Its
     time-of-flight fit gives 19.17 m.
   - Effect on our model: the floor is at y = −1340 mm or about −1090 mm. **A tape measure or photo of the capsule height
     above the floor decides this, not the literature.**
2. **Li-PE thickness: 100 mm (Weiss15, ADD1, ADD2) or 200 mm (Tanaka25, from the FLUKA geometry).**
3. **Bunker size.** The 2011 proposal says about 7.9 × 7.8 m (search extract). It is close to the outside of the 2013
   drawing (7.7 × 7.8 m). A 2025 paper says "7 m long" (search extract, EPJ A 61 (2025) 215, not opened). I use the drawing.
4. **Duct: 60 cm (2012 news, search extract) or 80 cm (Bull14, Weiss15).** 80 cm is as built.
5. **Dump box.** The aerial photo shows 4.0 × 4.0 m, against 3.2 × 3.2 m of concrete. This may be a weather cover (guess).
6. **Pb above the collimator.** 0.57 m (Weiss15) or "60 cm" (Vlach18 p74). Same object, rounded.
7. **PE on or off.** SBR22 p5 says that removing the floor PE raises the background for all detectors. sTED22 p32 shows
   almost no change for one detector at 15 cm and one sTED at 5 cm.

## Most useful figures

| what to look at | picture | document page |
|---|---|---|
| Floor plan with dimensions, beam, door | `W/fig/intc_oct2013_p09_floorplan_crop.png` | INTC13 p9 |
| Long section of the building, dump to lab | `W/fig/intc_oct2013_hires-11.png` | INTC13 p11 |
| 3D view inside the bunker: crane, ducts, cable trays, pillars | `W/fig/intc_oct2013_hires-23.png`, `-22.png` | INTC13 p22–23 |
| Building on its pillars above the ISR and TT2A | `W/fig/intc_oct2013_hires-04.png` | INTC13 p4 |
| Whole FLUKA geometry, target to dump, and energy map | `W/fig/vlachoudis2018_p74_fluka_origin_background.png` | Vlach18 p74 |
| Neutron and photon maps close to the pipe | `W/fig/vlachoudis2018-75.png` | Vlach18 p75 |
| Pipe, valve, Pb stack, Li-PE and proposed 2026 shield | `W/fig/bacak2025_p13_shield_plan_2026.png` | ADD2 p13 |
| Photos of black and white PE on the floor, 2023 | `W/fig/bacak2025_p11_PE_layers_2023.png` | ADD2 p11 |
| Collimator table and Pb section | `W/fig/weiss2015_nima799-04.png` | Weiss15 p4 |
| Dump section | `W/fig/weiss2015_nima799-05.png` | Weiss15 p5 |
| Photo of the Li-PE disc and the station in 2014 | `W/fig/weiss2015_nima799-06.png` | Weiss15 p6 |
| Li-PE disc in FLUKA, side and top | `W/fig/tanaka2025_summer_report-04.png` | Tanaka25 p4 |
| Aerial photos, north up, 24 m and 180 m wide | `W/fig/bldg380_swissimage_24m_northup.png`, `..._180m_...` | Aerial |

## Looked for and not found

- **What shielding stood on the floor in July–August 2026.** No public document describes it. ADD2 is a request from
  November 2025, and I found no report that it was carried out.
- Which second collimator was in place for the X17 run. The 2026 X17 slides (`W/mengoni_x17_2026.pdf`) do not say.
- CERN-INTC-2012-029 and INTC-O-013 in full, the INTC-P-587 addendum texts, and the CDS photo archive. CDS answers
  automatic requests with a "not a bot" page, and I did not go around it. Dylan can open them in a browser:
  https://cds.cern.ch/record/1357914 , https://cds.cern.ch/record/2856441 , https://cds.cern.ch/record/1746358 .
- CERN-THESIS-2017-354 (STEFF at EAR2, FLUKA shielding study): https://repository.cern/records/97dwp-acd78 . The file
  (38 MB) was over the size limit of the fetch tool, so it was not read.
- Barros et al., JINST 10 (2015) P09003 (hall background optimisation): no open copy found.
- Doorway height, crane rail height, concrete type and density, wall lining, pipe diameters and wall thicknesses in the
  hall, window materials of the current beam pipe, and the exact angle between the bunker and the EAR1 line.
- Public EDMS drawings of the hall.
- A shutter for EAR2: none of the sources above mentions one.

## parts/web.json

9 parts: walls, roof, floor, 19 t door and the Li-PE disc. **The walls, roof, floor and Li-PE are also in n_TOF's FLUKA
geometry.** They are there as a cross-check, so the model should use only one set. The door block is probably the only new
object. The levels follow Weiss15 (floor y = −1340 mm).
