"""Rules of merge_live.py (stage3_r5).  The full check is the closure: the merge fed with the pass-2 candidates gives back stage3_r4 (README of r5)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'pass2/r5'))
import merge_live as M


def test_shape_cut_only_for_d_before_30_ms():
    d = pd.DataFrame(dict(arm=['D', 'D', 'D', 'D', 'A'], t_since_flash_ns=[2e7, 2e7, 2e7, 4e7, 2e7], x_q_sum=[1., 9, 1, 9, 9], y_q_sum=1., x_n_strips=[9, 9, 61, 9, 9], y_n_strips=9))
    assert M.shape_ok(d).tolist() == [True, False, False, True, True]


def test_acceptance():
    arm = np.array(list('AADDDBA')); ms = np.array([6., 40, 21, 21, 21, 6, np.nan]); q = np.array([700., 700, 700, 350, 700, 700, 700]); live = np.array([0, 0, 1, 1, 0, 0, 0], bool)
    a = M.acceptance(arm, ms, q, live)
    assert 0 < a[0] < .9 and a[1] == 1 and a[2] < a[3] < 1 and np.isnan(a[4]) and a[5] == 1 and np.isnan(a[6])
