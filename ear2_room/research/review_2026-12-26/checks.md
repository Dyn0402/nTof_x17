# checks: could these objects exist together?

Basis: `ear2_room/out/parts_all.json` of 26 December 23:38 (1144 parts; copy: `lead.json`). Six days were checked: 29 June, 7, 13, 14 and 20 July, 5 August.
Output of the checker: `run_before.txt` (lead's model) and `run_after.txt` (with my `changes.json`), both with `--all`.

## The checker

`check_model.py [parts.json] [--day ...] [--only overlap,support,rest,room,dates,mass,symmetry,fields] [--all] [--jobs 4] [--json f] [--self-test]`

- Every shape has an exact distance function. This gives the depth, the volume of an overlap, the shortest shift that clears it, and a lower limit of every gap.
- An overlap is an ERROR if more than half of the smaller part is inside the other, or if clearing it needs more than twice the stated errors. It is "within errors" if the shift is below the stated errors.
- Support is a graph of contacts (gap up to 5 mm). Gas, liquid, air ducts and cables carry nothing. The set-up is also tested as one body: its centre of mass must lie between the places that carry it.
- **Validation.** The self-test has 30 synthetic cases with known answers and passes. On the final model 3 million random points on 20 July hit 13 overlapping pairs, and the checker had all 13. On the original model it was 113 of 113.
- **Speed.** The default run took 15 s and six days with `--all` took 17 s, with 4 processes. With the laptop overloaded (load 40) six days took 108 s. Before it was several minutes. The faster version agrees with the older one within 0.22 mm on 774 pairs.
- **Limits.** A gap is a lower limit. Friction, glue, tape and screws are not known to the checker. It does not compare with photos. A hollow object drawn solid is only found through its mass.

## What I changed (`changes.json`, 8 new parts, 15 changed parts)

| Parts | Fix | Certainty |
|---|---|---|
| `chk_corner_*` (8 new) | The chambers and SiPM walls (45 kg, 196 parts) ended 18 mm from the frame posts. Photo 0701_094517324 shows a metal block in the notch of the lower corner bracket DA, against the post. Drawn 17.8 x 20 x 27.2 mm. | Block DA lower: photo. The other seven: assumed equal. |
| `room_lift_rod_s`, `_n` | 11 mm west. The rods join the steel block of the lifting gear to its two vertical profiles (0717_090034150), but they ended 11 mm in front of the block. Without them nothing carried the west side: the set-up (147 kg) rested only on the two east columns, with its centre of mass 1035 mm outside. | within the position error (50 mm) |
| `photo_stand_new_leg0-3` | 25 mm longer. The top plate with the 10 kg crate hung 25 mm above the legs. | mechanical |
| `cab_top_supply`, `cab_top_meter` | 5 mm down onto the rack lid. | mechanical |
| `photo_sector_plates` | 10 mm down onto the floor. | mechanical |
| `pf_target_disc` | 1.25 mm up, onto its plate. | mechanical |
| `pile_cap_white`, `_boss`, `pf_target_plate`, `pf_target_disc`, `pile_target_rod`, `pile_target_arm` | End date 14 July, was 15 July. Everything of the new state starts on 15 July, so the cap and the new neck stood in the same place on that day. | The B4C came out during 15 July. The model has whole days only. |

After these changes no ERROR is left, and the chambers, walls, frame and capsule have a chain of contacts to the columns. As one body the set-up stands on 7, 13, 14 and 20 July and 5 August: on ledges at the two east columns, and on the lifting gear at the west column.

## What is still physically wrong, ranked

| # | Problem | Size | Judgement | Proposed fix | Owner |
|---|---|---|---|---|---|
| 1 | Pile pieces whose centre of mass is not over what carries them. Heaviest: `pf_brown_m_july` (26 kg, 124 mm outside), `pf_pb_d` (21 kg, 13 mm), `pf_brown_m_aug` (20 kg, 56 mm), `pf_pink_sw1` (14 kg, 57 mm). | 27 pieces of the pile are listed, tilts of 12 to 100 mm | Position uncertainty, or a missing brick below. | Tilt them onto the lower neighbour, or add the hidden brick. The checker names the neighbour. | pile |
| 2 | `infn_plate_top_A-D` with their boards stand 21 mm outside the frame. Nothing holds them. | 0.5 kg each | Model error: spacers or a wrong place. | Look for the spacer in the photos. | arms |
| 3 | Rack: `cab_rack_nim` 40 mm, `cab_rack_psu` 33 mm, `cab_rack_dream` 20 mm from the nearest support. | 57 kg | Rails missing in the model. | Add rails or widen the front panels to the posts. | cables |
| 4 | `cab_rack_rail10` is 34 mm inside `pile_bpe_sw_july`. | 77 cm3 | Position uncertainty (87 mm). | Move the slab or the rack. A photo with both is needed to choose. | cables, pile |
| 5 | `photo_crane_beam` with the hoist (741 kg) ends 110 mm from the east wall. Nothing carries it. Room says that the brackets are not drawn. | 110 mm | Carrier not drawn. | Add the brackets, or run the beam to the wall. | room |
| 6 | `room_duct_e` cuts the corner of `room_crane_hoist`. | 122 mm | Position uncertainty (413 mm). | Lower the duct, or move the hoist along its beam. | room |
| 7 | `hold_w_2_A` is 17 mm inside `ls_bottle_A`, on the early bottle too. | 27 cm3 | Position uncertainty (17 mm). | Move the bottle up 17 mm. Bins proposes the same. | arms |
| 8 | Hanging without a carrier: `photo_target_panel` 35 mm from the pipe, `photo_lamp_w1/w2` 55 mm from the tray, wire basket 28 mm, crane pendant, `pile_simon_foil` 72 mm, `pile_sheet_low` 50 mm, `arm_marex_target`. | up to 27 kg (basket) | Hangers not drawn. Pile says that the sheet and the square are meant to hang. | Add a hanger or a tape where it is seen. | room, pile, arms |
| 9 | Cables that end in the air: `cab_hv_B2` 40 mm, `cab_sig_stand` 71 mm, `cab_fall_blue` 66 mm, `cab_sig_east` 29 mm. | below 1 kg | Cosmetic. | Extend to the connector. | cables |
| 10 | Pump line, valve and gauge run 7 mm into each other; `pf_sheet` 2 mm into the ring and the pipe; gas monitor head 5 mm into its post. | below 21 cm3 | Joints drawn without a cut. | Cut the line, or accept. Geant4 needs a decision. | pile |
| 11 | Epoch texts are missing for days on which parts change: 30 June, 1, 3, 7, 13 and 21 July. | | Text only. | Add the days, or move the dates to an epoch. | lead |

Fine, although the checker lists them: `pile_lipe_disc_low` is below the floor face because it sits in the floor hole. The four INFN and light-guide parts of 5 to 14 mm gap are inside glued or taped assemblies. The door opening and 800 mm behind it are free. No object has an impossible mass; `photo_white_pump` (80.6 kg) is at the upper edge of the range I assumed (10 to 80 kg).

The ground outside: `fluka_door` and `fluka_soil_top` overlap the plan's laboratory floor by 200 mm. This shows only with the layer "Ground, tunnel, neighbouring lab".

## Not settled, not checked

- I looked at renders of the stand, the rack and arm A on 20 July, and at 0701_094517324 and 0810_073843910. I did not compare the rest of the final model with photos.
- The seven other corner blocks are not confirmed by a photo.
- Bins reports that the outer ends of the west beam are not seen. The model lets the northern one end free.
- Arms: the masses turned onto A are A 50, B 39, C 40 and D 54 kg. I did not trace each difference on the final model.

## Question for Dylan

- Did the west side of the frame hang on the chain hoist at the west column during the run? The model now says so. I infer it from the geometry, not from a photo that shows the joint to the frame.
- Were there metal blocks between the black corner brackets and the frame posts at all eight corners?
