#!/usr/bin/env python3
"""gap_closure.py -- the n_TOF gap estimators on simulated muons whose drift gap we choose.

The digitiser (ntof_cosmics/g4_digi/digitise.py) puts straight muons through a drift gap G at velocity v, adds them to real quiet triggers of
run_145 (20 samples of 60 ns, as in production) and the drift column is read exactly as on the data: colsum.cluster as in vt_acq.py, the box fit to the
median stack as in vt_table.py.  Written per (arm, G, v): the strip sums, the cluster rms and strip count and the true tangents.
v = G / T with T close to the data, or the bundle velocity.  --atten adds an exponential loss of charge with drift time (1/e length [mm]).

    gap_closure.py ARM --gap 28 --v 38.6 [--n 600] [--atten 0] [--jobs 5] --out OUT.npz
"""
import argparse, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
REPO = Path('/home/dylan/PycharmProjects/nTof_x17')
WD = os.environ.get('WORK_DATA', '/media/ucla/work')
os.environ.setdefault('X17_G4_W_MESH', '35.1'); os.environ.setdefault('X17_W_STRIP', '35.1')
os.environ.setdefault('WFT_BEAM_BASE', f'{WD}/ntof_pass1/runs/')
sys.path[:0] = [str(REPO), str(REPO / 'rerun/model_audit/followups/fa_gas_v_tilt'), str(REPO / 'rerun/ntof')]
QX = {'A': (1710., 1.041), 'C': (1789., 1.014), 'D': (1750., 1.03)}     # median x charge and y/x of pass-2 run_145 tracks; D: mean of A and C


def one(j):
    import colsum
    from ntof_cosmics.g4_digi import digitise as DG
    rng = np.random.default_rng(j['seed'])
    st = DG.straight_steps(rng, j['u'], j['v0'], j['tu'], j['tv'])
    if j['atten'] > 0:
        st = st.assign(edep=st.edep * np.exp(-(DG.W_MESH - st.w) / j['atten']))
    W = DG.digitise_event(st, j['ov'], j['t0'], j['adc'], j['split'], j['v'], rng)
    out = []
    for p in 'xy':
        r = colsum.cluster(W[p], DG._ST['noise'][p], DG._ST['pos_maps'][p], np.zeros(512, bool))
        out.append(None if r is None else (r[1], r[2], r[4], r[5], W[p][r[0]].sum(0)))
    return j['tu'], j['tv'], out, W['x'].astype(np.float16), W['y'].astype(np.float16)


def init(b, state, gap):
    from ntof_cosmics.g4_digi import digitise as DG
    DG.worker_init(b, state, 3); DG.GAP_MM = gap


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('arm'); ap.add_argument('--gap', type=float, required=True); ap.add_argument('--v', type=float, required=True)
    ap.add_argument('--n', type=int, default=600); ap.add_argument('--atten', type=float, default=0.); ap.add_argument('--jobs', type=int, default=5)
    ap.add_argument('--q-scale', type=float, default=1.)
    ap.add_argument('--seed', type=int, default=1); ap.add_argument('--out', required=True)
    a = ap.parse_args()
    from ntof_cosmics.g4_digi import digitise as DG
    from ntof_cosmics.g4_digi.sim_bundle import build
    from wft.calib import CalibrationBundle
    import ntof_recipe as NR
    NR.install(a.arm, 'pass2')
    b = Path(f'{WD}/ntof_pass2/g4_sim/bundles/{a.arm}_sim')
    if not (b / 'bundle.json').exists():
        build(f'{WD}/ntof_pass1/bundles/pf/{a.arm}_E2_beam', str(b))
    cal = CalibrationBundle.load(str(b)); pin = {int(k): float(v) for k, v in cal.t0_abs['x'].items()}
    ov = DG.Overlay(a.arm, 'run_149', 'cosbounce_cos_0001', '260806_15H06_001'); state = ov.state(); rng = np.random.default_rng(a.seed)
    q, yx = QX[a.arm]; split = 1 / (1 + yx); adc = a.q_scale * q / (224 * split)
    J = [dict(u=rng.uniform(-120, 120), v0=rng.uniform(-60, 60), tu=rng.uniform(-.5, .5), tv=rng.uniform(-.5, .5), ov=o, t0=pin.get(int(o['ftst_x']), -10.) + rng.normal(-20, 12),
              adc=adc, split=split, v=a.v, atten=a.atten, seed=int(rng.integers(1 << 31))) for o in (ov.events[i % len(ov.events)] for i in range(a.n))]
    with ProcessPoolExecutor(a.jobs, initializer=init, initargs=(str(b), state, a.gap)) as ex:
        R = list(ex.map(one, J, chunksize=8))
    z = {}
    for k, p in enumerate('xy'):
        ok = [r for r in R if r[2][k] is not None]
        z[f'{p}_tan'] = np.array([r[k] for r in ok]); C = [r[2][k] for r in ok]
        for i, n in enumerate(('nsig', 'ncl', 'rms', 'smax')):
            z[f'{p}_{n}'] = np.array([c[i] for c in C])
        z[f'{p}_S'] = np.array([c[4] for c in C], np.float32); z[f'{p}_sat'] = z[f'{p}_smax'] >= 3370
    np.savez_compressed(a.out, tx=np.array([r[0] for r in R]), ty=np.array([r[1] for r in R]), Wx=np.array([r[3] for r in R]), Wy=np.array([r[4] for r in R]), posx=state['pos_maps']['x'], posy=state['pos_maps']['y'], noisex=state['noise']['x'], noisey=state['noise']['y'], gap=a.gap, v=a.v, atten=a.atten, **z); print(a.arm, a.gap, a.v, len(R), {p: len(z[f'{p}_tan']) for p in 'xy'}, flush=True)


if __name__ == '__main__':
    main()
