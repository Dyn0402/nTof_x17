#!/usr/bin/env python3
"""closure.py -- does the reconstruction give a digitised track its true angle?  Median of reco tan / true tan per chamber and view.

Gate (pass-2 audit plan, step 6): straight muons, 1.00 +- 0.005.  The median, never a line fit (outliers pull the fit).
Only |true tan| in 0.08-0.5 enters the ratio; near-normal tracks are judged by the median difference instead.
    closure.py <parquet> [...]
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ntof_cosmics.g4_digi.digitise import y_view  # noqa: E402

rng = np.random.default_rng(1)
rows = []
for f in sys.argv[1:]:
    R = pd.read_parquet(f)
    _, ty = y_view(R)
    for p, t, r in (('x', R.tan_u, R.x_tan_theta), ('y', R.tan_v, pd.Series(ty, R.index))):
        ok = R[f'{p}_ok'].eq(True) & np.isfinite(r)
        s = ok & t.abs().between(0.08, 0.5)
        q = (r / t)[s].to_numpy()
        b = [np.median(rng.choice(q, len(q))) for _ in range(400)]
        n = ok & (t.abs() < 0.08)
        row = dict(file=Path(f).stem, view=p, events=len(R), fitted=ok.mean(), n=len(q), median_ratio=np.median(q), err=np.std(b),
                   near_normal_diff_mrad=1e3 * np.median((r - t)[n]), rms68_mrad=1e3 * np.percentile((r - t)[s].abs(), 68))
        for lo, hi in ((0.08, 0.2), (0.2, 0.35), (0.35, 0.5)):
            z = s & t.abs().between(lo, hi)
            row[f'r_{lo}-{hi}'] = np.median((r / t)[z]) if z.sum() > 20 else np.nan
        row['r_neg'], row['r_pos'] = np.median((r / t)[s & (t < 0)]), np.median((r / t)[s & (t > 0)])
        rows.append(row)
print(pd.DataFrame(rows).round(4).to_string(index=False))
