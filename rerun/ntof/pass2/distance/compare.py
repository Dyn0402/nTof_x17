#!/usr/bin/env python3
"""compare.py -- the finished pass-2 chains at the two chamber distances, on the same beam runs and the same cosmic lines.

    compare.py --old $WORK_DATA/ntof_pass2/d234 --new $WORK_DATA/ntof_pass2/d239 --runs 86,100,145,156
Writes results/compare_{beam,heldout,scale,same_tracks}.csv.  beam = spline_map_fit.beam_metrics on the late tracks of the
final view; scale = slope of the chamber tangent against the A-C line tangent before and after the map; same_tracks =
track by track difference of the final tangents (the part of the change that is not one common factor is the rms).
"""
import argparse, json, subprocess, sys, tempfile
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; REPO = HERE.parents[3]; sys.path.insert(0, str(REPO))
from rerun.ntof.stage3 import spline_map as SM  # noqa: E402


def slope(j, t, rng):
    def f(i):
        jj, tt = j[i], t[i]; k = np.ones(len(jj), bool)
        for _ in range(5):
            p = np.polyfit(jj[k], tt[k], 1); r = tt - np.polyval(p, jj); k = np.abs(r) < 2.5 * 1.4826 * np.median(np.abs(r[k]))
        return p[0]
    n = len(j); return f(np.arange(n)), np.std([f(rng.integers(0, n, n)) for _ in range(60)])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--old', required=True); ap.add_argument('--new', required=True); ap.add_argument('--runs', default='86,100,145,156')
    ap.add_argument('--out', default=str(HERE / 'results')); a = ap.parse_args(); runs = {f'run_{r}' for r in a.runs.split(',')}; D = {'234.6': Path(a.old), '239.6': Path(a.new)}
    rng = np.random.default_rng(3); beam, held, sc, lt = [], [], [], {}
    for lab, d in D.items():
        t = pd.read_parquet(d / 'map/late_tracks_final.parquet'); t = t[t.run.isin(runs)]; lt[lab] = t
        with tempfile.TemporaryDirectory() as tmp:
            t.to_parquet(f'{tmp}/l.parquet', index=False)
            subprocess.run([sys.executable, '-W', 'ignore', str(REPO / 'rerun/ntof/improve/spline_map_fit.py'), 'beam', '--late', f'{tmp}/l.parquet', '--out', f'{tmp}/b.csv'], check=True, capture_output=True)
            beam.append(pd.read_csv(f'{tmp}/b.csv').assign(distance=lab))
        held.append(pd.read_csv(d / 'map/heldout.csv').assign(distance=lab))
        L = pd.read_parquet(d / 'lines/lines.parquet'); M = json.load(open(d / 'map/angle_map.json'))
        for arm in 'AC':
            s = arm.lower(); F = SM.fields(M, arm, L[f'x_local_{s}'].to_numpy(float), L[f'y_local_{s}'].to_numpy(float))
            for vi, v in enumerate('xy'):
                j = M['maps'][arm]['g'][vi] * L[f'j{v}'].to_numpy(float); t = L[f'tan{v}_{s}'].to_numpy(float)
                for m, tt in (('no map', t), ('map', (t - F[vi]) / (1 + F[vi + 2]))):
                    k = np.isfinite(tt) & (np.abs(tt - j) < .1) & (np.abs(j) < .4); q = slope(j[k], tt[k], rng); sc.append(dict(distance=lab, arm=arm, view=v, sample=m, n=int(k.sum()), slope=q[0], err=q[1]))
    B, H, S = pd.concat(beam), pd.concat(held), pd.DataFrame(sc)
    key = [c for c in ('run', 'subrun', 'tag', 'event_id', 'arm', 'track_id') if c in lt['234.6'] and c in lt['239.6']]; print('join on', key)
    w = lt['234.6'].merge(lt['239.6'], on=key, suffixes=('_o', '_n')); st = []
    for arm, g in w.groupby('arm'):
        h = 'z' if arm in 'BD' else 'x'; n = 'x' if h == 'z' else 'z'
        for v in (h, 'y'):
            o, q = ((g[f'd_{v}_map_{s}'] / g[f'd_{n}_map_{s}']).to_numpy() for s in 'on'); k = np.isfinite(o) & np.isfinite(q); r, c = np.polyfit(o[k], q[k], 1)
            st.append(dict(arm=arm, view='x' if v == h else 'y', n=int(k.sum()), only_old=int((lt['234.6'].arm == arm).sum() - len(g)), only_new=int((lt['239.6'].arm == arm).sum() - len(g)), ratio=r, offset=c, rms=float(np.std(q[k] - r * o[k] - c))))
    T = pd.DataFrame(st); pd.set_option('display.width', 220)
    for n, t in (('beam', B), ('heldout', H), ('scale', S), ('same_tracks', T)): t.to_csv(f'{a.out}/compare_{n}.csv', index=False)
    print(B[B['map'] == 'view'][['distance', 'arm', 'n', 'core_tan', 'cellrms', 'f15', 'exc15', 'exc15_err', 'w68_mm', 'x_cross', 'x_cross_err']].sort_values(['arm', 'distance']).round(4).to_string(index=False))
    print(H[H.model.isin(['none', 'spline_lines', 'spline_joint'])].pivot_table(index=['arm', 'view', 'model'], columns='distance', values=['n_clean', 'sig_clean', 'sig_clean_err']).round(5).to_string())
    print(S.pivot_table(index=['sample', 'arm', 'view'], columns='distance', values=['slope', 'err']).round(4).to_string()); print(T.round(5).to_string(index=False))


if __name__ == '__main__':
    main()
