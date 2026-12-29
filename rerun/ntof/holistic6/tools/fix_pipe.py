#!/usr/bin/env python3
"""fix_pipe.py <in dir> <out dir> -- correct the beam pipe in the tables of export_room*.py (round 5, role slow).
Windows: "plastic" (three times too much hydrogen) -> "kapton".  Foot, lowest flange, lower pipe and its joint: steel -> aluminium, mass scaled by the density.
The tables themselves are not public. Needs MX17_Full_Geant main from 2026-12-29 (material "kapton")."""
import sys
from pathlib import Path
I, O = map(Path, sys.argv[1:]); O.mkdir(parents=True, exist_ok=True)
WIN = {'photo_pipe_up_window', 'pf_window'}; AL = {'pf_pipe_foot', 'pf_pipe_low_flange', 'pf_pipe_low', 'pf_joint_low'}
for f in sorted(I.glob('*.txt')):
    out, n = [], 0
    for l in f.read_text().splitlines():
        c = l.split('|')
        if len(c) > 5 and c[0] in WIN and c[2] == 'plastic': c[2] = 'kapton'; n += 1
        elif len(c) > 5 and c[0] in AL and c[2] == 'SS': c[4] = f'{float(c[4]) * 2.7 / float(c[3]):.5g}'; c[2], c[3] = 'Al', '2.7'; n += 1
        out.append('|'.join(c))
    if n: (O / f.name).write_text('\n'.join(out) + '\n')
    print(f'{f.name}: {n} lines changed' if n else f'{f.name}: no beam pipe, not copied')
