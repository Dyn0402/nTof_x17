#!/usr/bin/env python3
"""sim_bundle.py -- the bundle the digitised Geant4 is generated and reconstructed with (pass-2 audit plan, step 6).

The digitiser simulates an ideal chamber: a flat mesh, straight drift lines, one drift velocity.  The data bundles divide
the tangent by kw and apply the bow block of the real chamber, so a simulated track read 3-10 % steep through them
(rerun/ntof/improve/reaudit/OPEN_QUESTIONS.md, item 7).  This copy of a data bundle removes exactly those corrections
(kw = 1, no w0, no bow, no angle or v map) and keeps everything the signal is made of (kernel, template, gains, diffusion,
drift velocity, t0 pins, dead and hot lists, pairing).

    sim_bundle.py <data bundle> <out dir>
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def build(src: str, out: str):
    from wft.calib import CalibrationBundle
    cal = CalibrationBundle.load(src)
    dropped = dict(kw=dict(cal.kw or {}), w0=dict(cal.w0 or {}), bow=bool(cal.bow), angle_map=bool(cal.angle_map),
                   v_map=bool(getattr(cal, 'v_map', None)))
    cal.kw, cal.w0, cal.bow, cal.angle_map, cal.v_map = {'x': 1.0, 'y': 1.0}, {}, {}, {}, {}
    cal.provenance = dict(cal.provenance or {}, sim_bundle=dict(made_by='ntof_cosmics/g4_digi/sim_bundle.py', src=str(src),
                                                                dropped=dropped))
    cal.save(out, note='simulation bundle: ideal chamber (kw 1, no bow, no maps)')
    chk = CalibrationBundle.load(out)
    assert dict(chk.kw) == {'x': 1.0, 'y': 1.0} and not chk.bow and not chk.w0 and not chk.angle_map
    print(f'{src} -> {out}; v {chk.v_drift}; dropped {dropped}')


if __name__ == '__main__':
    build(*sys.argv[1:3])
