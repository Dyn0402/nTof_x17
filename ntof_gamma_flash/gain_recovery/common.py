"""common.py -- shared definitions of the gain-recovery (sag) study.

Population P0 (the one every number uses unless said otherwise):
  * pass-1 stage-3 analysis view, production sub-runs stat090 from run_79 on, chambers A, C, D
    (B has no angle, so no path length, so no q_per_len; chamber A is dropped in run_79 and run_81: connector 8 dead);
  * `gated` (quality + acceptance |tan| < 0.5), q_per_len finite and < 1e5 (q_per_len is null where the fitted
    drift column rails, and the 1e20 runaway fits are cut);
  * 1 ms <= t_since_flash < 76 ms;
  * pulse type from the per-pulse intensity: parasitic 300e10 < e10 < 500e10, dedicated e10 > 700e10
    (the intensities are bimodal at ~410 and ~850; the 600-700 gap is empty).
Normalisation: q / q_ref where q_ref is the median q_per_len of the same (chamber, sub-run) at 40-76 ms (all pulse types
pooled), so that HV, gas and gain differences between sub-runs drop out.  x = q/q_ref, lx = log10(x).
"""
import os
import numpy as np

WORK = os.environ.get('WORK_DATA', '/media/ucla/work')
SAG = f'{WORK}/nTof_x17/gamma_flash/sag'
FIG = f'{WORK}/nTof_x17/gamma_flash/out/gain_recovery'
RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
ARMS = ['A', 'C', 'D']
T_EDGES = np.geomspace(1.0, 76.0, 16)          # ms, 15 log bins
T_MID = np.sqrt(T_EDGES[:-1] * T_EDGES[1:])
LATE = (40.0, 76.0)
LX_EDGES = np.arange(-1.5, 3.2001, 0.01)       # log10(x) bins for the histograms
LX_CUT = np.log10(0.7)                          # truncation of the gain fit: x > 0.7
POS_EDGES = [-1e9, -70.0, 70.0, 1e9]            # mm bands in y_local and x_local
E10_PAR = (300.0, 500.0)
E10_DED = (700.0, 1e9)
