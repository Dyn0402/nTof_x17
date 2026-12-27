# Dylan's answers on the survey (2026-12-27), and what they change

1. The spans were measured with a tape measure, from the front of one aluminium frame edge to the front of the opposite one. The precision is "probably some millimeter".
2. The corners should have been touching. The frame was built for modules without the Rohacell on the back, so the chambers had to be moved around, but in the end all touched. The box may not be totally square.
3. The stack of the module was read again from the CAD (`rerun/ntof/pass2/gaps/team/foil/cad.py`): readout plane, 30.00 mm aluminium frame, 0.05 mm cathode, 5.00 mm aluminium window flange, 0.06 mm Mylar on the front of the flange.
   The front of the aluminium is therefore 35.05 mm from the bottom of the frame, where the readout board sits. No gasket thickness adds to this: the seals sit in grooves.

With a tape error of 3 to 4 mm, in place of the assumed 1 mm, the combination rests on the corner steps and on the photos. It gives strip planes at 238.5 mm (B, D) and 239.9 mm (A, C).
The tape measured metal and not a bulged window, so the bulge is excluded. The values in use (239.6 and 239.1 mm) stay, with an error of 0.7 mm. The as-built depth has no measurement of its own (0.3 mm assumed).

## What the 3.x cm numbers are (2026-12-27, second answer)

Dylan drew the whiteboard. He does not remember what was measured, but he believes that the 3.x cm numbers were the real measurement. Our reading (inferred) is `fig_corner_steps.png`.
The chambers form a pinwheel: one end of each chamber touches the front of its neighbour, and the other end sticks out past the front of the other neighbour. The number is this overhang.
It fits for three reasons. The photos of 2 July show this pinwheel. The frame is 440 mm wide, and "44" is written on a second sketch on the same board. 44 cm minus the overhang gives the two spans:
3.10 (D) and 3.15 (B) give 40.9 and 40.85 cm for A–C (written: 40.9); 3.27 (A) and 3.46 (C) give 40.7 and 40.5 cm for B–D (written: 40.8).
The spans could therefore have been calculated or checked from the overhangs, so the tape may not be an independent measurement. Without it, overhangs and photos give 407.0 and 409.8 mm,
and strip planes at 238.5 and 239.9 mm. The values in use and the error of 0.7 mm do not change.
Half of each overhang is the sideways shift of the chamber in the analysis (16.35, 15.75, 17.3, 15.5 mm), so these numbers were already used.

## Chambers that are not exactly at 90 degrees (Dylan's question, 2026-12-27)

The geometry (`ntof_tracking/reco/geometry.py`) puts every chamber at exactly 0, 90, 180 or 270 degrees. The turn is corrected in A, C and D by the angle map, which is fitted on muon lines through two
opposite chambers and contains a tilt that is free at every place of the chamber. A turn of the chamber is a uniform tilt, so the map takes it out.
- Size of the turns: overhangs give B against D 4.5 mrad (0.26 degrees) and A against C 1.2 mrad (0.07 degrees); photos give up to 0-4 mm over 440 mm, that is up to 9 mrad (0.5 degrees).
- Toy (`yaw_toy.py`): a turn of 5 mrad gives 5.0 mrad without the map and 0.25 mrad with it. The image of the capsule moves by less than 0.1 mm.
- Not removed: a sideways shift of one chamber. 1 mm turns the A-C pair by 2 mrad (0.12 degrees) against B and D. It cancels for pairs in one chamber and for A-C pairs.
- Chamber B has no angle map, so its turn is not corrected (a few mrad; its angle scale is known to 10 % only).
- Check with muons through neighbouring chambers (`yaw.py`, expectation 0 +- 4 mrad fixed before): turn A +11, C -5, D -1 mrad. The two sides differ by 18 to 36 mrad, because these muons cross the edges,
  where the map is badly known. The test therefore only excludes a turn above about 10-15 mrad (my judgement). It is not a precise confirmation.
