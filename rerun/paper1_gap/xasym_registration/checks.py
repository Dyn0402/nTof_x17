"""checks.py -- robustness of one_phase.py: blind test per session, without the Y-share correction, and the phase of the survey
used with no free phase on the M3-selected near-vertical tracks of 2026-11-30 (rerun/paper1_gap/sharing)."""
import json, os
import numpy as np, pandas as pd
import survey as S, one_phase as O
rng = np.random.default_rng(2); out = {}


def blind(U, W, s, a, J, nb=60):
    p, _ = O.fit(U, W, a, J); cc, cs = O.proj(s, O.ph(p, U, W))
    if cc > 0: p[:3] = [np.pi - p[0], -p[1], -p[2]]; cc = -cc
    b = []
    for _ in range(nb):
        i = rng.integers(0, len(U), len(U)); q, _ = O.fit(U[i], W[i], a[i], J[i], start=p); x, y = O.proj(s[i], O.ph(q, U[i], W[i]))
        b.append([q[1], q[2], x, y, np.degrees(np.arctan2(y, -x))])
    e = np.std(b, 0)
    return dict(n=len(U), phi0=float(p[0] % (2 * np.pi)), a=[float(p[1]), e[0]], b=[float(p[2]), e[1]], B=p[4:].tolist(), cos=[float(cc), e[2]], sin=[float(cs), e[3]],
                psi=[float(np.degrees(np.arctan2(cs, -cc))), e[4]])


show = lambda k, o: print(f"{k:34s} n {o['n']:5d} phi0 {o['phi0']:.2f} a {o['a'][0]:+.2f}+-{o['a'][1]:.2f} b {o['b'][0]:+.2f}+-{o['b'][1]:.2f} B {np.round(o['B'],2)} cos {o['cos'][0]:+.3f}+-{o['cos'][1]:.3f} sin {o['sin'][0]:+.3f}+-{o['sin'][1]:.3f} psi {o['psi'][0]:+.0f}+-{o['psi'][1]:.0f}", flush=True)
for b in ('det3 June-15', 'det2'):
    U, W, s, a, J, ss = O.prep(b)
    for i, x in enumerate(ss):
        m = J[:, i] > 0
        if m.sum() < 1500: continue
        sm = s[m] - s[m].mean(); k = f'{S.NAME[b]} {x[5:]}'
        out[k] = blind(U[m], W[m], sm, a[m], np.ones((m.sum(), 1))); show(k, out[k])
    U, W, s, a, J, ss = O.prep(b, yshare=False)
    k = f'{S.NAME[b]} no Y-share correction'; out[k] = blind(U, W, s, a, J); show(k, out[k])
# transfer: phase plane of the survey, applied to the M3 tracks; f1 and a1 = -aQ * f1-like (aQ is normalised to the neighbours)
J1 = json.load(open('results/one_phase.json'))
SW = os.path.join(os.environ.get('WORK_DATA', os.path.expanduser('~/x17_local')), 'nTof_x17/paper1_gap_sharing')
for ch in 'ABE':
    d = pd.read_parquet(f'{SW}/shapes_{ch}.parquet'); d = d[(d.view == 'x') & ~d.sat & np.isfinite(d.aQ) & (d.aQ.abs() < 1) & (d.f1 < 3)]
    p = J1[ch]['joint']['phase']; f = p[0] + p[1] * d.U.values + p[2] * d.W.values
    L = lambda y: np.linalg.lstsq(np.c_[np.ones(len(f)), np.cos(f), np.sin(f), d.tan, d.tan ** 2, d.lnamp], y, rcond=None)[0][1:3]
    y1, y2 = d.f1.values, -d.aQ.values
    i = [rng.integers(0, len(f), len(f)) for _ in range(200)]
    X = np.c_[np.ones(len(f)), np.cos(f), np.sin(f), d.tan, d.tan ** 2, d.lnamp]
    bs = np.array([[*np.linalg.lstsq(X[j], y1[j], rcond=None)[0][1:3], *np.linalg.lstsq(X[j], y2[j], rcond=None)[0][1:3]] for j in i]).std(0)
    v = [*L(y1), *L(y2)]
    out[f'M3 tracks {ch}'] = dict(n=len(f), f1_cos=[v[0], bs[0]], f1_sin=[v[1], bs[1]], a_cos=[v[2], bs[2]], a_sin=[v[3], bs[3]])
    print(f"M3 tracks {ch} n {len(f)}: f1 cos {v[0]:+.3f}+-{bs[0]:.3f} sin {v[1]:+.3f}+-{bs[1]:.3f} | asymmetry cos {v[2]:+.3f}+-{bs[2]:.3f} sin {v[3]:+.3f}+-{bs[3]:.3f}")
json.dump(out, open('results/checks.json', 'w'), indent=1, default=float)
