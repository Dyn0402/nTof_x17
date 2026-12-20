#!/usr/bin/env python3
"""access_check.py -- does one angle map hold on both sides of the 27 July access?

Clean A-C cosmic lines, residual after the fitted map, averaged in 100 mm cells for each period: before the access (runs
80 and 81-82 era, few lines), and early / late after it as the control.  chi2 compares the cell means of two periods
after removing one common offset; the control pair says what a stable chamber gives.

    access_check.py --lines lines.parquet --map angle_map.json [--out x.json]
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import chi2 as X2
REPO = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(REPO))
from rerun.ntof.stage3 import spline_map as SM  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--lines', required=True); ap.add_argument('--map', required=True); ap.add_argument('--out'); a = ap.parse_args()
    L = pd.read_parquet(a.lines); M = json.load(open(a.map)); rn = L.run.str.replace('run_', '').astype(int)
    per = {'before 27 Jul (run <= 82)': rn <= 82, 'after, runs 83-120': (rn > 82) & (rn <= 120), 'after, runs > 120': rn > 120}
    print({k: int(v.sum()) for k, v in per.items()}); out = []
    for arm in 'AC':
        s = arm.lower(); x, y = L[f'x_local_{s}'].to_numpy(float), L[f'y_local_{s}'].to_numpy(float)
        f = SM.fields(M, arm, x, y); g = M['maps'][arm]['g']
        for vi, v in enumerate('xy'):
            j = g[vi] * L[f'j{v}'].to_numpy(float); t = L[f'tan{v}_{s}'].to_numpy(float)
            for lab, r in (('no map', t - j), ('map', (t - f[vi]) / (1 + f[vi + 2]) - j)):
                ok = (np.abs(r) < .1) & (np.abs(j) < .45); c = np.floor((x + 200) / 100).clip(0, 3) * 4 + np.floor((y + 200) / 100).clip(0, 3); S = {}
                for k, m in per.items():
                    d = pd.DataFrame(dict(c=c, r=r))[ok & m.to_numpy()].groupby('c').r.agg(['median', 'size', lambda q: 1.4826 * np.median(np.abs(q - q.median()))])
                    d = d[d['size'] >= 8]; d['e'] = 1.2533 * d.iloc[:, 2] / np.sqrt(d['size']); S[k] = d
                ks = list(per)
                for p, q in ((ks[0], ks[1]), (ks[1], ks[2])):
                    z = S[p].join(S[q], lsuffix='1', rsuffix='2', how='inner')
                    if len(z) < 3: continue
                    D, w = z.median1 - z.median2, 1 / (z.e1 ** 2 + z.e2 ** 2); o = float((w * D).sum() / w.sum()); ch = float((w * (D - o) ** 2).sum())
                    out.append(dict(arm=arm, view=v, sample=lab, pair=f'{p} vs {q}', cells=len(z), offset=o, offset_err=float(w.sum() ** -.5), rms=float((D - o).std()), chi2=ch, p=float(X2.sf(ch, len(z) - 1))))
    R = pd.DataFrame(out); print(R.round(4).to_string(index=False))
    if a.out: json.dump(out, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
