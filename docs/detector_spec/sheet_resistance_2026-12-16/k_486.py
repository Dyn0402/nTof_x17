#!/usr/bin/env python3
"""k_486.py -- the conversion constant K of synthesis.py (rho_s = K / D) with the resistive strips as built.

synthesis.py uses K = 14.2e-4 mm2/ns at 1 MOhm/sq. That number came from the response solver with the production
insulator (25 um polyimide + 28 um prepreg) but with the resistive strips of the time, 550 um on 800 um (540 on 800 on the
nx 1560 grid of the products). Since 2026-12-16 the strips are 486 um wide on the 780 um pad pitch, with the gaps over
the pad centres (ledger section 2), and MX17_Geant's response/common/constants.py carries that pattern.

This script solves the W1 Y kernels at 1 MOhm/sq on the full-resolution grid (nx 3120, ny 512; the same solver and the
same estimator as `prod_insulator.py w1`), with the deposit on the centre of a strip, and fits
sigma^2(t) = sigma_p^2 + 2 D t along the strip (spread.py). Since D_fit is proportional to 1/rho_s,
K = D_fit(1 MOhm/sq) in mm2/ns x 1e4 is the constant of synthesis.py. Only the Y kernels are solved (the X kernels do
not enter the spread along the strips), which keeps the memory near 2 GB.

    MX17_GEANT=~/CLionProjects/MX17_Geant OMP_NUM_THREADS=4 python k_486.py            -> k_486.json, k_486.txt
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, os.path.expanduser(os.environ.get('MX17_GEANT', '~/CLionProjects/MX17_Geant')))
from response.common import constants as C      # noqa: E402
from response.solver import kernels as K       # noqa: E402
from response.solver import spread as SP       # noqa: E402

RHO = 1e6


def main():
    st = C.get_stack()
    times = K.log_times(60)
    t0 = time.time()
    sy, gy = K.y_kernels(RHO, None, times, nx=3120, ny=512, verbose=False, stack=st)
    out = dict(stack=C.RESPONSE_STACK, esl_width_um=C.ESL_WIDTH_UM, esl_pitch_um=C.ESL_PITCH_UM, rho_s=RHO,
               c_prime_sheet_uF_m2=st.c_prime() * 1e6, D_sheet_m2_s=1.0 / (RHO * st.c_prime()), rows={})
    # deposits on a strip centre, on the strip edge region and (for reference) on a gap centre over a pad centre
    xw = C.SUPERPERIOD_M / 2
    xw -= np.mod(xw, C.ESL_PITCH_M)                  # a strip centre (phase 0) near the box centre
    for name, ph in (('strip_centre', K.STRIP_CENTRE_PHASE_M), ('quarter_strip', C.ESL_WIDTH_M / 4),
                     ('gap_centre', K.GAP_CENTRE_PHASE_M)):
        x0 = xw + ph
        ix = int(np.argmin(np.abs(sy.x - np.mod(x0, C.SUPERPERIOD_M))))
        G = gy[0][:, :, ix].astype(float) + gy[1][:, :, ix].astype(float)
        sig = SP.sigma_of_t(sy.y, G)
        sp, D = SP.fit_spread(times, sig)
        out['rows'][name] = dict(x_um=float(sy.x[ix] * 1e6), esl_phase_um=float(K.esl_phase(sy.x[ix]) * 1e6),
                                 sigma_p_um=sp * 1e6, D_fit_m2_s=D, D_ratio=D / out['D_sheet_m2_s'],
                                 K_1e4_mm2_ns=D * 1e6 / 1e9 * 1e4,
                                 t_one_pitch_ns=SP.time_to_spread(sp, D) * 1e9)
    out['seconds'] = round(time.time() - t0, 1)
    (HERE / 'k_486.json').write_text(json.dumps(out, indent=1))
    lines = [f"stack {out['stack']}, strips {C.ESL_WIDTH_UM:g} on {C.ESL_PITCH_UM:g} um, rho_s 1 MOhm/sq, "
             f"sheet c' {out['c_prime_sheet_uF_m2']:.4f} uF/m2, D_sheet {out['D_sheet_m2_s']:.4f} m2/s"]
    for k, r in out['rows'].items():
        lines.append(f"{k:<14} phase {r['esl_phase_um']:6.1f} um  sigma_p {r['sigma_p_um']:6.1f} um  "
                     f"D_fit {r['D_fit_m2_s']:.4f} m2/s  D_fit/D_sheet {r['D_ratio']:.3f}  "
                     f"K {r['K_1e4_mm2_ns']:.2f}e-4 mm2/ns  t(pitch) {r['t_one_pitch_ns']:.0f} ns")
    lines.append('synthesis.py used K = 14.2e-4 mm2/ns (550/800 um strips)')
    (HERE / 'k_486.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
