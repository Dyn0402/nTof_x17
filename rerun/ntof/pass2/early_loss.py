#!/usr/bin/env python3
"""early_loss.py -- what are the early gated tracks of pass 1 that pass 2 no longer has (chambers A and C)?

Each gated track is matched to the other pass in the same event and chamber (nearest mesh position within 5 mm).  Per
time bin: counts, share matched, median charge and the capsule fraction f15 (|miss of the axis| < 15 mm, horizontal), next
to f15 with the positions shuffled inside the bin (what unrelated tracks give).
"""
import argparse
import numpy as np, pandas as pd
C = ['tag', 'event_id', 'arm', 'x_local', 'y_local', 'p0_x', 'p0_z', 'd_x', 'd_z', 't_since_flash_ns', 'gated', 'x_q_sum', 'y_q_sum']


def load(d, f):
    t = pd.read_parquet(f'{d}/{f}', columns=C); t = t[t.gated.fillna(False).astype(bool) & t.arm.isin(['A', 'C'])]
    return t.assign(sub=f, ms=t.t_since_flash_ns / 1e6).reset_index(drop=True)


def matched(a, b):
    a = a.assign(i=np.arange(len(a))); m = a.merge(b, on=['sub', 'tag', 'event_id', 'arm'], suffixes=('', '_2'))
    ok = np.hypot(m.x_local - m.x_local_2, m.y_local - m.y_local_2) < 5
    return np.isin(np.arange(len(a)), m.i[ok])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--new', required=True); ap.add_argument('--old', required=True)
    ap.add_argument('--tables', nargs='+', required=True); ap.add_argument('--src', type=float, default=-10.); ap.add_argument('--out'); a = ap.parse_args()
    n = pd.concat([load(a.new, f) for f in a.tables], ignore_index=True); o = pd.concat([load(a.old, f) for f in a.tables], ignore_index=True)
    n['m'], o['m'] = matched(n, o), matched(o, n); rng = np.random.default_rng(1); out = []
    for arm in 'AC':
        for lo, hi in ((0, 3), (3, 6), (6, 10), (10, 15), (15, 20), (20, 100)):
            for lab, t in (('both', n[n.m]), ('only pass 1', o[~o.m]), ('only pass 2', n[~n.m])):
                g = t[(t.arm == arm) & (t.ms >= lo) & (t.ms < hi)]
                if len(g) < 50: continue
                s = -g.p0_z.to_numpy() * (g.d_x / g.d_z).to_numpy(); p = g.p0_x.to_numpy()
                out.append(dict(arm=arm, ms=f'{lo}-{hi}', sample=lab, n=len(g), qx=g.x_q_sum.median(), qy=g.y_q_sum.median(),
                                f15=np.mean(np.abs(p + s - a.src) < 15), f15_shuffled=np.mean(np.abs(p + rng.permutation(s) - a.src) < 15)))
    R = pd.DataFrame(out); print(R.round(3).to_string(index=False)); R.to_csv(a.out, index=False) if a.out else None


if __name__ == '__main__':
    main()
