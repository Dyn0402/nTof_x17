#!/usr/bin/env python3
"""gap_bench.py -- the bench drift gaps of A, C, D with exactly the n_TOF recipe of gap_lines.py.

Same clean-track selection, same strip-cluster sum (colsum.plane_pass), same box fit of the median column and the same X template as at n_TOF.
v_ang = v kw x slope of the bow-corrected tangent on the M3 reference tangent (no gap, no time constant), as kappa at n_TOF; the raw
strip speed would be 1-6 % low because the dished mesh tilts the drift lines and angle and position are correlated on the bench.  T_true = T_box / ratio, with the
ratio from simulated muons at the bench's higher charge (q-scale 5, gap_closure.py) and the row's own |tan| distribution.

    gap_bench.py extract <row dir name> <det>   -> $WORK_DATA/ntof_pass2/gaps/bench/<row>/mx17_<det>/col.npz   (raw decoded files on the desktop)
    gap_bench.py fit                            -> results/gap_bench.csv
"""
import copy, glob, json, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path('/home/dylan/PycharmProjects/nTof_x17/rerun/ntof/pass2/gaps'); REPO = HERE.parents[3]
sys.path[:0] = [str(REPO), str(HERE), str(REPO / 'rerun/model_audit/followups/fa_gas_v_tilt'), str(REPO / 'rerun/ntof/vt'), str(REPO / 'mx_june_cosmic_qa'), str(REPO / 'cosmic_bench_analysis')]
O = Path('/media/ucla/work/ntof_pass2/gaps/team/skeptic/bench'); ARM = {'3': 'A', '6': 'C', '7': 'D'}
KEY = {('long_run', '6'): 'g_det6_long', ('long_run', '7'): 'g_det7_long', ('hv', '6'): 'g_det6_hv', ('hv', '7'): 'g_det7_hv', ('long_run_resist_490V_drift_1000V', '3'): 'sat_det3'}


def extract(row, det):
    import colsum
    from qa_config import get_config
    from wft import io as wio
    cfg = get_config(KEY[(row if (row, det) in KEY else 'hv', det)]); run, sub = cfg.RUN, (row if (row, det) in KEY else row)
    pm = wio.strip_position_map(cfg); out = {}
    for p, feu in (('x', cfg.MX17_FEU_X), ('y', cfg.MX17_FEU_Y)):
        fs = wio.subrun_files('/media/ucla/work/ntof_pass2/gaps/team/skeptic/raw/', run, sub, feu); T = [(f, pm[feu], [], 3370.) for f in fs]; r = []
        with ProcessPoolExecutor(3) as ex:
            for f, o in ex.map(colsum.plane_pass, T):
                r += [(wio.file_tag(f), e, v[2], v[3], v[4], v[5], v[8], v[9]) for e, v in o.items()]
        for i, n in enumerate(('tag', 'eid', 'nsig', 'ncl', 'cen', 'rms', 'sat', 'S')): out[f'{p}_{n}'] = np.array([q[i] for q in r])
        print(row, det, p, len(fs), 'files', len(r), flush=True)
    np.savez_compressed(O / row / f'mx17_{det}' / 'col.npz', **out)


def fit():
    import colsum, gap_lines as GL, gap_methods as M
    rng = np.random.default_rng(2); rows = []
    for f in sorted(O.glob('*/mx17_*/col.npz')):
        det = f.parent.name[-1]; arm = ARM[det]; c = GL.Cal(arm); c.sims = [M.sim(s) for s in sorted(glob.glob(str(M.SIM / f'q5/sim_{arm}_g*.npz')))]
        t = pd.read_parquet(f.parent / 'bow_gate_table.parquet').reset_index(); z = np.load(f, allow_pickle=True)
        t = t[(t.n_tracks == 1) & t.x_ok & t.y_ok & t.x_quality_ok.astype(bool) & t.y_quality_ok.astype(bool) & (t.x_n_candidates == 1) & (t.y_n_candidates == 1) & (t.Chi2X < 1) & (t.Chi2Y < 1) & (t.NClusX == 4) & (t.NClusY == 4)]
        b = json.load(open(f.parent / 'calib_bundle/bundle.json')); vb, kwb = b['v_drift'], b['kw']
        if det == '7': t = t[t.x_p0 > 200]                       # card 1 badly seated that night (rerun/det7_pogo)
        for p in 'xy':
            q = pd.DataFrame(dict(acq_tag=z[f'{p}_tag'], event_id=z[f'{p}_eid'].astype(int), i=np.arange(len(z[f'{p}_eid'])), nsig=z[f'{p}_nsig'], ncl=z[f'{p}_ncl'], rms=z[f'{p}_rms'], sat=z[f'{p}_sat']))
            m = t.merge(q, on=['acq_tag', 'event_id']); m = m[(~m.sat.astype(bool)) & (m.nsig >= 5) & (m.ncl == 1) & (m[f'tan_ref_{p}'].abs() < .5)]
            if len(m) < 100: print('few', f, p, len(m)); continue
            d = dict(j=m[f'tan_ref_{p}'].to_numpy(), w=m[f'{p}_tan_theta'].to_numpy() * vb * kwb[p], rms=m.rms.to_numpy(), S=z[f'{p}_S'][m.i.to_numpy()].astype(float), vt=np.ones(len(m)))
            C = c.curves(p, d['j'], rng); g = GL.gaps(d, c, C, 1.); n = len(m)
            B = pd.DataFrame([GL.gaps({k: v[i] for k, v in d.items()}, c, C, 1.) for i in (rng.integers(0, n, n) for _ in range(30))]).std()
            rows.append(dict(arm=arm, row=f.parts[-3], view=p, n=n, colmax=np.median(d['S'].max(1)), T_box=g['T_box'], box_over_true=np.polyval(C['ratio'], g['T_box']), v_ang=g['v_ang'], dur=g['dur'], dur_err=B.dur, width=g['width'], width_err=B.width))
    R = pd.DataFrame(rows); print(R.round(3).to_string(index=False)); R.to_csv('gap_bench_425_465.csv', index=False)


if __name__ == '__main__':
    extract(*sys.argv[2:4]) if sys.argv[1] == 'extract' else fit()
