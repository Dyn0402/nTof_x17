#!/usr/bin/env python3
"""scint_cal.py -- energy calibration of the plastic bars and the SiPM wall groups of the n_TOF set-up (role escale, 2026-12-26).

    from scint_cal import plastic_MeV, plastic_mV, wall_MeV, wall_mV, edge, smear_mV, triggers
    E, dE = plastic_MeV(amp_mV, 'C1')            # deposited energy of an electron, and the scale error (1 sigma)
    m     = smear_mV(E_MeV, 'C1', rng)           # simulated deposit -> mV with the measured resolution
    ok    = triggers(E_bar, E_wall, 'C', rng)    # simulated deposits [n,2], [n,4] in MeV -> arm trigger with the edges in mV

mV = k L / (1 + c L) for the plastics (L = light in MeV of a 1 MeV electron; L/E = 1.012 for electrons of 1.5-4 MeV, 1.001 for gammas), mV = k E for the wall sums (both ends, middle of the bar).
Amplitudes are digitiser mV (0.0306 mV per ADC count) at the production HV (since 19 July 2026). Not for the B4C runs 224450-454 (other HV). Bar 1 is Geant4's BackScintL on every arm.
Wall D group 4: the edge moves with the run; give run=.
Tables of 26 December, second version: the 12B sample has its decay points in the wrap of the capsule at the beam offset (10, 4.5) mm. The first version had them 2 % inside the wrap (edges change by < 3 %)."""
import os, numpy as np, pandas as pd
_T = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'scint_cal_tables')
P = pd.read_csv(_T + '/plastic.csv').set_index('bar'); W = pd.read_csv(_T + '/wall.csv').set_index('grp'); ED = pd.read_csv(_T + '/edges.csv').set_index('ch')
LE = 1.012                                   # light per deposited MeV, electrons (12B, 1.5-4 MeV)
_G = np.array([float(c[4:]) for c in P.columns if c.startswith('err_')])
#: wall D group 4, edge [mV] by run (scint, dstep.py); 38.4 elsewhere up to run_132
D4 = {135: 49.2, 141: 52.8, 143: 41.5, 145: 42.0, 160: 40.1, 162: 37.2}

def _err(L, bar): return np.interp(L, _G, P.loc[bar, [f'err_{g:g}' for g in _G]].to_numpy(float))
def plastic_mV(E, bar, le=LE): L = np.asarray(E, float) * le; r = P.loc[bar]; return r.k * L / (1 + r.c * L)
def plastic_MeV(mV, bar, le=LE):
    r = P.loc[bar]; m = np.asarray(mV, float); L = m / (r.k - r.c * m); return L / le, _err(L, bar) * (1 + r.c * L) * L / le
def wall_mV(E, grp): return W.k[grp] * np.asarray(E, float)
def wall_MeV(mV, grp): E = np.asarray(mV, float) / W.k[grp]; return E, E * W.err[grp] / W.k[grp]
def _pearson(L, z, a, b):
    L = np.maximum(L, 1e-4); r = np.sqrt(a * a / L + b * b); g = np.clip(1.4 * r, 1e-3, 2.); return L * np.maximum(1 + r * (2 / g) * (np.maximum(g / 6 * (z - g / 6) + 1, 0) ** 3 - 1), 0)
def smear_mV(E, bar, rng, le=LE):
    E = np.asarray(E, float); r = P.loc[bar]; L = _pearson(E * le, rng.normal(size=E.shape), r.a, r.b); return np.where(E > 0, r.k * L / (1 + r.c * L), 0.)
def smear_wall_mV(E, grp, rng): E = np.asarray(E, float); r = W.loc[grp]; return np.where(E > 0, r.k * _pearson(E, rng.normal(size=E.shape), r.a, r.b), 0.)
def _d4(run):                                 # runs after 132 without a measurement take the nearest measured run
    if run is None or run <= 132: return float(ED.edge_mV['WD4'])
    return D4[min(D4, key=lambda r: abs(r - run))]
def edge(ch, run=None): return _d4(run) if ch == 'WD4' else float(ED.edge_mV[ch])     # 'A1' plastic, 'WA1' wall
def triggers(Ebar, Ewall, arm, rng, run=None, scale=1.):
    p = np.stack([smear_mV(np.asarray(Ebar)[:, i], f'{arm}{i+1}', rng) * scale for i in (0, 1)], 1); w = np.stack([smear_wall_mV(np.asarray(Ewall)[:, i], f'{arm}{i+1}', rng) for i in range(4)], 1)
    return (p > [edge(f'{arm}{i+1}') for i in (0, 1)]).any(1) & (w > [edge(f'W{arm}{i+1}', run) for i in range(4)]).any(1), p, w

if __name__ == '__main__':                    # self test: round trip, and the edges of the table
    for b in P.index:
        E = np.linspace(.5, 8, 16); assert np.allclose(plastic_MeV(plastic_mV(E, b), b)[0], E); e, d = plastic_MeV(edge(b), b); assert abs(e - ED.edge_MeV_e[b]) < .01, (b, e); print(b, f'edge {edge(b):.1f} mV = {e:.2f} +- {d:.2f} MeV')
    for g in W.index: e, d = wall_MeV(edge('W' + g), g); print('W' + g, f'{e:.3f} +- {d:.3f} MeV')
    r = np.random.default_rng(1); m = smear_mV(np.full(200000, 3.), 'A1', r); assert abs(m.mean() / plastic_mV(3., 'A1') - 1) < .01; print('ok')
