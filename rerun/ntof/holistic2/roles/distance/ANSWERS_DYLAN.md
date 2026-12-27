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
