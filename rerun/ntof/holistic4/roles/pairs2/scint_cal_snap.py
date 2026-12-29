#!/usr/bin/env python3
"""scint_cal.py -- energy calibration of the plastic bars and the SiPM wall groups of the n_TOF set-up (role escale, 2026-12-26).

    from scint_cal import plastic_MeV, plastic_mV, wall_MeV, wall_mV, edge, smear_mV, triggers
    E, dE = plastic_MeV(amp_mV, 'C1', run=224570)   # deposited energy of an electron, and the scale error (1 sigma)
    m     = smear_mV(E_MeV, 'C1', rng, period='prod')   # simulated deposit -> mV with the measured resolution
    ok    = triggers(E_bar, E_wall, 'C', rng, run=145)   # simulated deposits [n,2], [n,4] in MeV -> arm trigger with the edges in mV

Plastics, response 'tube' (default since 2026-12-29, role response of round 4): mV = R F(k L / R) with F(u) = u (1 + (u/s)^p)^(-q/p).
L is the light in MeV of a 1 MeV electron (L/E = 1.012 for electrons of 1.5-4 MeV, 1.001 for gammas). The photomultiplier compresses at a fixed
pulse height at the TUBE, whatever the voltage. The digitiser saw the tube through a passive split until 17 July 2026 (R = 1) and through a
fan-out after it (R = 1.4-2.1). Every period has its own gain k. The borders were found in the raw n_TOF trees (step of the pulse height at
fixed rate per proton), not taken from the logbook:
    none     224345-354          no target, 9-10 July (voltage not known, path inferred; k from the 2.223 MeV line: NO other check)
    pre      224450-467          B4C and first 3He, 14-16 July (not 224466, the voltage scan)
    jul17    224490-492          17-18 July
    jul18    224493-505          18-19 July
    jul19    224507-513          19-20 July
    prod     224516 on, DREAM run_60 on     with beam
    beamoff  the same voltages without beam (cosmics, sources): C1 has 10 % less gain than with beam, the others 0-3 %
run= (n_TOF number, or DREAM number from 60 on) or period= is REQUIRED: without it, and for any run outside these ranges, the plastic functions
raise a ValueError. Say period='prod' if you mean production.
Errors (err_* columns, second value of plastic_MeV) contain the common energy scale of 2.5 %, the gain of the bar and period, and the position of the bend (5 %,
C1 10 %). In run 224457 the bars A1, B2 and D2 hardly reach the bend: they fit a straight line as well, so that run does not test their law.
Without power there also: everything above 8 MeV in 'none'.
Trigger edges and the wall scales are those of production; triggers() refuses other periods.
Response 'old' (26 December) is mV = k L / (1 + c L) for production only; it was used for every period and is wrong by up to 10 % at 5 MeV and more above
(at 7 MeV in 224457 it has the wrong bars compressed). Select it with X17_SCINT_CAL=old in the environment or use('old'). `P` is always the old table.
Walls: mV = k E for the sums (both ends, middle of the bar).
Amplitudes are digitiser mV (0.0306 mV per ADC count). Bar 1 is Geant4's BackScintL on every arm.
Wall D group 4: the edge moves with the run; give run=.
Tables of 26 December, second version: the 12B sample has its decay points in the wrap of the capsule at the beam offset (10, 4.5) mm. The first version had them 2 % inside the wrap (edges change by < 3 %)."""
import os, numpy as np, pandas as pd
_T = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'scint_cal_tables')
P = pd.read_csv(_T + '/plastic.csv').set_index('bar'); W = pd.read_csv(_T + '/wall.csv').set_index('grp')
T = pd.read_csv(_T + '/plastic_tube.csv').set_index(['period', 'bar'])
_ED = {'old': pd.read_csv(_T + '/edges.csv').set_index('ch'), 'tube': pd.read_csv(_T + '/edges_tube.csv').set_index('ch')}
LE = 1.012                                   # light per deposited MeV, electrons (12B, 1.5-4 MeV)
_G = np.array([float(c[4:]) for c in P.columns if c.startswith('err_')])
#: wall D group 4, edge [mV] by run (scint, dstep.py); 38.4 elsewhere up to run_132
D4 = {135: 49.2, 141: 52.8, 143: 41.5, 145: 42.0, 160: 40.1, 162: 37.2}

_GT = np.array([float(c[4:]) for c in T.columns if c.startswith('err_')]); _LG = np.geomspace(1e-3, 200., 12001)

def use(response):
    """Choose the plastic response: 'tube' or 'old'."""
    global RESPONSE, ED
    if response not in _ED: raise ValueError(f"response '{response}' is not 'tube' or 'old'")
    RESPONSE = response; ED = _ED[response]
use(os.environ.get('X17_SCINT_CAL', 'tube'))

#: beam-off runs at the production voltages: n_TOF (cosmics and sources), DREAM (ntof_cosmics/results/cosmic_runs.csv)
BEAMOFF = {*range(224588, 224597), *range(224608, 224614), 224626, *range(224678, 224688)}
BEAMOFF_DREAM = {68, 72, 73, 74, 80, 83, 85, 87, 89, 91, 93, 95, 97, 99, 101, 103, 105, 107, 109, 111, 113, 115, 117, 119, 121, 123, 125, 127, 129, 131, 133,
                 134, 136, 138, 140, 142, 144, 146, 148, 149, 151, 153, 155, 157, 159}
_RANGES = [(224345, 224354, 'none'), (224450, 224467, 'pre'), (224490, 224492, 'jul17'), (224493, 224505, 'jul18'), (224507, 224513, 'jul19'), (224516, 224715, 'prod')]

def period_of(run):
    """Period of an n_TOF run (224xxx) or of a DREAM run (60-167). Raises ValueError for a run without a known plastic gain."""
    run = int(run)
    if run in BEAMOFF or run in BEAMOFF_DREAM: return 'beamoff'
    if 60 <= run <= 167: return 'prod'
    if run != 224466:
        for lo, hi, name in _RANGES:
            if lo <= run <= hi: return name
    raise ValueError(f'no plastic response for run {run}: voltage or signal path changed in it or is not known')
def _per(run, period):
    if period is None and run is None: raise ValueError("the plastic gain differs by up to a factor 9 between the periods: give run= or period= (period='prod' for production)")
    if period is None: return period_of(run)
    if period not in T.index.get_level_values(0): raise ValueError(f'unknown period {period!r}; known: {", ".join(T.index.get_level_values(0).unique())}')
    if run is not None and period_of(run) != period: raise ValueError(f'run {run} is in period {period_of(run)}, not {period}')
    return period
def _light_mV(L, bar, run=None, period=None):
    L = np.asarray(L, float)
    if RESPONSE == 'old': r = P.loc[bar]; return r.k * L / (1 + r.c * L)
    r = T.loc[(_per(run, period), bar)]; u = r.k * np.maximum(L, 0) / r.R; return r.R * u * (1 + (u / r.s) ** r.p) ** (-r.q / r.p)
def _err(L, bar): return np.interp(L, _G, P.loc[bar, [f'err_{g:g}' for g in _G]].to_numpy(float))
def plastic_mV(E, bar, le=LE, run=None, period=None): return _light_mV(np.asarray(E, float) * le, bar, run, period)
def plastic_MeV(mV, bar, le=LE, run=None, period=None):
    m = np.asarray(mV, float)
    if RESPONSE == 'old': r = P.loc[bar]; L = m / (r.k - r.c * m); return L / le, _err(L, bar) * (1 + r.c * L) * L / le
    c = _light_mV(_LG, bar, run, period); L = np.where(m > c[0], np.interp(m, c, _LG), m * _LG[0] / c[0])      # energy, and its error = error of the curve / local slope
    slope = np.interp(L, _LG, np.gradient(np.log(c), np.log(_LG))); e = np.interp(L / LE, _GT, T.loc[(_per(run, period), bar), [f'err_{g:g}' for g in _GT]].to_numpy(float)); return L / le, L / le * e / slope
def wall_mV(E, grp): return W.k[grp] * np.asarray(E, float)
def wall_MeV(mV, grp): E = np.asarray(mV, float) / W.k[grp]; return E, E * W.err[grp] / W.k[grp]
def _pearson(L, z, a, b):
    L = np.maximum(L, 1e-4); r = np.sqrt(a * a / L + b * b); g = np.clip(1.4 * r, 1e-3, 2.); return L * np.maximum(1 + r * (2 / g) * (np.maximum(g / 6 * (z - g / 6) + 1, 0) ** 3 - 1), 0)
def smear_mV(E, bar, rng, le=LE, run=None, period=None):
    E = np.asarray(E, float); r = P.loc[bar] if RESPONSE == 'old' else T.loc[(_per(run, period), bar)]; L = _pearson(E * le, rng.normal(size=E.shape), r.a, r.b); return np.where(E > 0, _light_mV(L, bar, run, period), 0.)
def smear_wall_mV(E, grp, rng): E = np.asarray(E, float); r = W.loc[grp]; return np.where(E > 0, r.k * _pearson(E, rng.normal(size=E.shape), r.a, r.b), 0.)
def _d4(run):                                 # DREAM run numbers; runs after 132 without a measurement take the nearest measured run
    if RESPONSE != 'old' and run is not None and run > 1000: raise ValueError(f'the edge of wall D group 4 needs the DREAM run number, not {run}')
    if run is None or run <= 132: return float(ED.edge_mV['WD4'])
    return D4[min(D4, key=lambda r: abs(r - run))]
def edge(ch, run=None): return _d4(run) if ch == 'WD4' else float(ED.edge_mV[ch])     # 'A1' plastic, 'WA1' wall
def triggers(Ebar, Ewall, arm, rng, run=None, scale=1., period=None):
    """run = DREAM run number (or, for arms A-C, n_TOF number): used for the plastic gain and for the edge of wall D group 4. Or period='prod' / 'beamoff'."""
    if RESPONSE == 'old': kw = {}
    else:
        period = _per(run, period); kw = dict(period=period)
        if period not in ('prod', 'beamoff'): raise ValueError(f'the trigger edges are those of production, not of period {period}')
    p = np.stack([smear_mV(np.asarray(Ebar)[:, i], f'{arm}{i+1}', rng, **kw) * scale for i in (0, 1)], 1); w = np.stack([smear_wall_mV(np.asarray(Ewall)[:, i], f'{arm}{i+1}', rng) for i in range(4)], 1)
    return (p > [edge(f'{arm}{i+1}') for i in (0, 1)]).any(1) & (w > [edge(f'W{arm}{i+1}', run) for i in range(4)]).any(1), p, w

if __name__ == '__main__':                    # self test: round trip, and the edges of the table. Measured checks: test_scint_cal.py
    kw = {} if RESPONSE == 'old' else dict(period='prod')
    for b in P.index:
        E = np.linspace(.5, 8, 16); assert np.allclose(plastic_MeV(plastic_mV(E, b, **kw), b, **kw)[0], E, rtol=1e-4); e, d = plastic_MeV(edge(b), b, **kw); assert abs(e - ED.edge_MeV_e[b]) < .01, (b, e); print(b, f'edge {edge(b):.1f} mV = {e:.2f} +- {d:.2f} MeV')
    for g in W.index: e, d = wall_MeV(edge('W' + g), g); print('W' + g, f'{e:.3f} +- {d:.3f} MeV')
    r = np.random.default_rng(1); m = smear_mV(np.full(200000, 3.), 'A1', r, **kw); assert abs(m.mean() / plastic_mV(3., 'A1', **kw) - 1) < .01; print('ok')
