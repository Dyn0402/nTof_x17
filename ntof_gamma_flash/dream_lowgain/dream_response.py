"""dream_response.py -- DREAM conversion constants for run_6 (600 fC range, 180 ns, 50 us CSA).

Uses the DREAM shaper model of MX17_Geant/response/dream/shaper.py (PZC pole + zeta=0.75
Sallen-Key, peaking 180 ns 5->100 %, optional residual CSA-pole high-pass beta with
tau = 50 us as set by reg1<31>=1 in run_6). It reports:
  - ADC per fC for a delta of charge (datasheet chain: 4096 ADC over the input range)
  - the area of the unit-peak impulse response (ns), so an integrated waveform
    (ADC x 20 ns samples) converts to charge with no ballistic deficit
  - the peak deficit (ballistic deficit) for a rectangular current of duration T
  - how much of the area a window of W us keeps when beta > 0
Writes results/dream_response.json.

    ../../.venv/bin/python dream_response.py
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.expanduser('~/PycharmProjects/MX17_Geant'))
from response.dream.shaper import DreamShaper  # noqa: E402

import dl_io as io  # noqa: E402

RUN6_REG1 = 0x891FD023      # run_6 cfg "Feu * Dream * 1 0x891F 0xD023", high word first
RANGES = {'600fC': 600.0, '200fC': 200.0}


def main():
    out = {}
    # run_6 reg1 decodes (decode_dream_cfg.py) to 180 ns peaking, 50 us CSA; build the shaper with
    # the same code and override tau via reg1_hi so it is 50 us.
    for beta in (0.0, 0.05, 0.25, 0.75):
        sh = DreamShaper(reg1=RUN6_REG1 & 0xFFFF, reg1_hi=RUN6_REG1 >> 16, reg6=0xFFFF, pzc_residual=beta,
                         dt_ns=1.0, t_max_ns=200000.0)
        h = sh.h
        t = sh.t
        area_ns = float(h[t < 8000].sum() * sh.dt_ns)
        area_3us = float(h[t < 3000].sum() * sh.dt_ns)
        rect = {}
        for T in (50, 100, 200, 300, 500, 700, 1000):
            i = np.zeros(20000)
            i[:T] = 1.0 / (T * 1e-9)           # unit charge spread over T ns (A*s = 1)
            y = sh.apply(i)
            rect[str(T)] = dict(peak_over_delta=float(y.max()), t_peak_ns=float(np.argmax(y)))
        out[f'beta_{beta}'] = dict(desc=sh.describe(), area_unit_peak_ns_8us=area_ns,
                                   area_unit_peak_ns_3us=area_3us, rect=rect)
    for k, r in RANGES.items():
        out[f'adc_per_fc_{k}'] = 4096.0 / r
    out['notes'] = ('adc_per_fc is the datasheet chain 4096 ADC / input range (2 V p-p into the 12-bit '
                    'FEU ADC). TPOT bench (Irakli, MX17_Geant FRESH_LOOK §19): measured gain ~10 % '
                    'below nominal at 0 pF, falling with input capacitance (−19 % at 1000 pF); NSW AC: '
                    'coupling-capacitor division. Neither measured on MX17 FEUs.')
    p = os.path.join(io.results_dir(), 'dream_response.json')
    json.dump(out, open(p, 'w'), indent=1)
    print(json.dumps({k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if kk != 'desc'})
                      for k, v in out.items()}, indent=1))


if __name__ == '__main__':
    main()
