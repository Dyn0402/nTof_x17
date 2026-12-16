#!/usr/bin/env python3
"""The bench angle bias near the four sides, ordered by what is left of each chamber's field-cage chain.

Reads rerun/paper1_figs/results/edge_angles.json (median of tan_fit - tan_ref per distance band, pass 1, golden rows).
A bias that pushes charge inwards is + on the low side and - on the high side; the table prints it with that sign
(+ = inwards). Usage: python3 docs/detector_spec/rework_2026-12-16/edge_bias_by_chain.py
"""
import json
from pathlib import Path
d = json.load(open(Path(__file__).resolve().parents[3] / 'rerun/paper1_figs/results/edge_angles.json'))
BANDS = (5., 10., 15., 20., 30.)
print('tan bias, + = inwards (tracks)   ' + '  '.join(f'{b:>4.0f}+ mm     ' for b in BANDS))
for det, name in (('det3', 'A, 3 resistors'), ('det6', 'C, 3 resistors'), ('det7', 'D, 3 resistors'), ('det4', 'E, 2 resistors'),
                  ('det2', 'B, no chain')):
    for side in ('x_lo', 'x_hi', 'y_lo', 'y_hi'):
        sg = 1 if side.endswith('lo') else -1
        r = {b['d_lo']: b for b in d[det][side]['dt' + side[0]]}
        print(f'{name:16s} {side}          ' + '  '.join(f"{sg * r[b]['m']:+.3f} ({r[b]['n']:3d})" for b in BANDS))
