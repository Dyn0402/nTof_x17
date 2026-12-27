# v_setup: critical review of the set-up around the beam axis

Layer: `changes.json` (71 drops, 76 sets, 371 adds), to be applied after all other layers. It was tested on the merged table of 1144 parts; the result has 1444 parts (`parts.json`, `room.html`).
Rebuild: `./go.sh` (`mk.py` writes the layer, `fixov.py` moves loose cables out of solid parts, then `build.py`). Pictures: `w/` (photo beside or above the render), `ov/` (wireframe overlays).
All errors are estimates from the photo poses. "Inferred" means that no photo shows it.

## Already right
Frame, detector holders, spill trays, liquid cells and their clamps, chambers, SiPM walls, INFN boards from 17 July, PMT positions, white rings, flash boxes, gauge, capsule, stand, crates and rack agree with the photos within about 20 mm in the overlays.

## Fixed
| What was wrong | Now | Photos |
|---|---|---|
| PMT housings of the plastics open at the top (16 paddle versions) | Closed cap, bottom ring, two connectors. Cap 3 mm and 30 g per connector are assumed | 0710_154225069, 0717_090034150, 0810_071940926, 0810_072340927 |
| Early paddles (to 14 July) 40 +- 15 mm too high and about 25 mm too close to the beam | y lowered by 40 mm, plane at 484-489 mm. Arm A is also moved by 43 +- 15 mm sideways. Measured on A only; height and distance are carried over to B, C and D (+- 40 mm) | 0714_142722875, 0714_142714149 |
| Early upper side clamp of A | 68 mm higher | 0714_142722875, 0714_142714149 |
| Bottles were grey octagons, 25-40 % too wide; B about 20 mm too high | Hollow bottle 92 +- 8 mm wide, body 115 mm; round foil sleeve of 108-116 mm; thin port tube with elbow. Total bottle mass kept at 0.12 kg | 0714_142726690, 0717_090359234, 2-7 photos per arm |
| 16 black wall-clamp blocks on the posts missing | Added, 47 x 30 x 18 +- 5 mm | 0717_090012749, 090036084, 090044738, 090359234, 0810_071943424 |
| Corner brackets of the walls in the wrong colour | Black | 0702_WA0003, 0707_073314942, 0722_081100684 |
| Gas: 8 thick filters, wrong connections, tubes leave to the west above the frame | 5 filters of 16 x 48 mm, chambers in series, blue and yellow tubes drop outside C at corner DC. Gas mass 0.369 -> 0.311 kg. The two bottom links and the way to the panel are inferred | 0702_WA0003, 0722_081059546, 0722_081100684, 0717_090025653, 0717_090012749 |
| Cable bundles drawn as thick smooth tubes ending in the air | Split into loose strands with ends on the PMT caps and boards. Red HV as single cables, black cables for the liquid PMTs. Total mass kept (21.39 -> 21.36 kg) | 0717_090034150, 090044738, 090103138, 0810_071929667, 071940926, 071943424 |
| Red cable in front of the lower board of D | One cable that comes down behind cell D and sags in front of the board | 0717_090012749, 0810_071940926, 071943424 |
| Earth strap at all dates | Silver, from the top bracket BA to the floor, ends 13 July (the true last day is between 7 and 14 July) | 0707_073318604, 0714_142722875 |
| INFN plates and boards in the first week | Upper plates of C and D and boards of B from 9 July; plates of A about 90 mm (upper) and 50 mm (lower) further south before 9 July | 0701_094514086, 0702_WA0003, 0707_073318604 |

## Not fixed
| What | Photos |
|---|---|
| White cable with red and black banana plugs on the post at corner BA is missing | 0717_090359234, 090103138, 090101882, 0810_071929667, 0810_072331838 |
| Spare loops of the blue and yellow gas tubes and the "Isobutane" flag outside corner DC are missing | 0717_090025653, 0717_090012749, 0810_071940926 |
| Brown bundles sweep in wide arcs over tray C and red cables cross from B to the west; the model keeps them compact | 0810_071935024 |
| Single red and brown cables that cross in front of cells B and C are only partly drawn | 0717_090025653, 0717_090012749 |
| Loose blue SiPM wires at B (1-9 July) are short loops; the stack of green boards on top of B on 7 July is missing | 0701_094514086, 0707_073314942 |
| Liquid cells bulge and have rounded shoulders; the model has flat faces. A yellow sliver of `ls_funnel` shows at the neck | 0717_090103138, 0717_090359234 |
| Small angle brackets, tape, zip ties, in-line connectors, profile grooves | most |
| Cable route in the pictures differs from the photo by up to about 100 mm; only the ends and the general route are right | all |

## Unsure
- The upper plate of B on 2 July may sit further toward C (0702_WA0003). The lower plate of A on 1 July may be about 20 mm lower (0701_094514086).
- On 14 July the early red and black strands stand as a dense bundle at corners BA and DA. 0714_142722875 does not show them at BA, and 0714_142726690 shows only a few cables. These routes are marked `guess`.
- 0804_070913644: the base profile of D is about 360 px off. This is probably an error of the pose, not of the model.
- The chamber HV cables along the posts are inferred (`guess`).
- The gas panel end: the cables role took both tubes west at y = 460 mm. Two photos show them outside corner DC, so I followed the photos.

## Overlaps
`ovl.py` tests every pair with an added or moved part (`ovl.txt`, limit 3 mm). 26 pairs with a solid part remain, the deepest 7.5 mm. Most are the port tube, its elbow and the bottle, which are really joined. Two early cables still touch: `vs_cab_hv_A_liquid2_early` (6 mm, at its own PMT and at a flash box) and `vs_cab_hv_D_liquid1_early` (6 mm, post DC). 243 pairs of loose cables touch each other; I left them, and a Geant4 export has to separate them or merge them.
The full `check_model.py` run did not finish and was stopped, so support, dates and mass were not checked with it.

## Photos
Compared with a render, and with a wireframe overlay of the corrected model (29): 0701_094514086, 0701_094517324, 0702_WA0003, 0707_073314942, 0707_073318604, 0710_154225069, 0714_142714149, 0714_142722875, 0714_142726690, 0717_090012749, 090014984, 090025653, 090029148, 090032624, 090034150, 090036084, 090044738, 090050496, 090101882, 090103138, 090108619, 090359234, 0722_081100684, 0810_071929667, 071935024, 071940926, 071943424, 072331838, 072340927.
The overlays were read as contact sheets (`ov/sheet0-3.jpg`), so they show errors above roughly 20 mm only. Not every photo was rendered again after the last change; the last renders are `w/n5_*`, `w/n6_*` and `w/n7_*`.
Render only: 0717_090105779, 0722_081059546, 0804_070913644. Without a pose: seven photos of 14 July evening (180720945 to 180729209), 0707_162652076, 162848536, 164447075, 0708_165108591, 0709_141823383, 0710_154212949, 0714_142718378. The evening of 14 July therefore has no measured comparison.

## Questions for Dylan
1. Did the two gas tubes run down outside corner DC to the panel, as the photos of 17 July and 10 August suggest?
2. When was the braided earth strap at corner BA removed (between 7 and 14 July)?
3. Were the four bottles filled, and with what? The model has them empty.
