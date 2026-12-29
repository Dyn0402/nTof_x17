#!/usr/bin/env python3
"""test_scint_cal.py -- the plastic response against MEASURED pulse heights of known energies, per run period (needs only the repository).

    python -m pytest ntof_calorimetry/test_scint_cal.py      or      python ntof_calorimetry/test_scint_cal.py

scint_cal_tables/plastic_checks.csv: the 2.223 MeV hydrogen line (shape of the spectrum in 38 runs, no rate used), the 478 keV line of 10B (B4C runs),
12B electrons on tracks, cosmic muons against Geant4. The gains of 'pre', 'jul17', 'jul18' and 'jul19' come from rates and not from these lines, so the line tests them.
Not independent: 'none' (its gain IS the line) and in part 'prod' (line, 12B and sources were averaged)."""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scint_cal as S
C = pd.read_csv(os.path.join(S._T, 'plastic_checks.csv')); BARS = list(S.P.index)
#: one run inside every period, and runs that must be refused
RUN = {'none': (224345, 224354), 'pre': (224450, 224457, 224467), 'jul17': (224490, 224492), 'jul18': (224493, 224503, 224505), 'jul19': (224507, 224513), 'prod': (224516, 224570, 60, 145), 'beamoff': (224678, 224590, 149)}
BAD = (224344, 224355, 224400, 224466, 224468, 224481, 224489, 224506, 224514, 224515, 224800, 59, 10)

def ratio(C):
    """light read from the measured mV / true light, one representative run per period"""
    return np.array([S.plastic_MeV(m, b, le=1., run=RUN[p][0])[0] / L for p, b, L, m in zip(C.period, C.bar, C.L, C.mV)])

def test_absolute():
    S.use('tube'); r = ratio(C); w = C.what.str.startswith('10B')
    e = np.array([S.plastic_MeV(m, b, le=1., run=RUN[p][0])[1] for p, b, m in zip(C.period, C.bar, C.mV)]) / C.L / r
    assert (np.abs(r - 1)[~w] < 3 * np.hypot(e, C.err)[~w]).all(), C[~w][np.abs(r - 1)[~w] > 3 * np.hypot(e, C.err)[~w]]
    assert (np.abs(r - 1)[w] < .12).all() and abs(r[w].mean() - 1) < .06          # weak test: 3-11 mV
    assert abs(r[~w].mean() - 1) < .04

def test_periods_agree():
    """the 2.223 MeV line of every period against the same bar in production: a wrong period or border shows here"""
    S.use('tube'); D = C[C.what.str.startswith('H ')].copy(); D['r'] = ratio(D); p = D.pivot(index='period', columns='bar', values='r')
    assert set(p.index) == {'none', 'pre', 'jul17', 'jul18', 'jul19', 'prod'} and not p.isna().any().any()
    assert (np.abs(p / p.loc['prod'] - 1) < .05).all().all(), p / p.loc['prod']

def test_wrong_period_is_seen():
    """power of the test: the line of 18-19 July read with the gain of 17 July (the fault of the first version) must fail"""
    S.use('tube'); D = C[C.what.str.startswith('H ') & (C.period == 'jul18')]
    r = np.array([S.plastic_MeV(m, b, le=1., period='jul17')[0] / L for b, L, m in zip(D.bar, D.L, D.mV)]); assert (np.abs(r - 1) > .15).sum() >= 4

def test_run_is_required():
    S.use('tube'); rng = np.random.default_rng(1); e = np.ones((4, 2)); w = np.ones((4, 4))
    def no(f, *a, **k):
        try: f(*a, **k)
        except ValueError: return
        raise AssertionError(f'{f.__name__}{a[-1:]}{k} did not raise')
    no(S.plastic_mV, 3., 'A1'); no(S.plastic_MeV, 100., 'A1'); no(S.smear_mV, 3., 'A1', rng); no(S.triggers, e, w, 'A', rng)
    for r in BAD: no(S.plastic_mV, 3., 'A1', run=r)
    no(S.triggers, e, w, 'A', rng, run=224457); no(S.triggers, e, w, 'D', rng, run=224570); no(S.plastic_mV, 3., 'A1', run=224457, period='prod')
    for p, R in RUN.items():
        for r in R: assert S.period_of(r) == p, (r, p)

def test_triggers_use_the_run():
    S.use('tube'); e = np.random.default_rng(2).uniform(1, 8, (20000, 2)); w = np.full((20000, 4), 1.)
    a = S.triggers(e, w, 'C', np.random.default_rng(3), run=145)[1]; b = S.triggers(e, w, 'C', np.random.default_rng(3), run=149)[1]
    assert .88 < np.median(b[:, 0] / a[:, 0]) < .97                                # C1 has 10 % less gain without beam

def test_inverse_and_errors():
    S.use('tube'); E = np.linspace(.3, 12, 60)
    for p in RUN:
        for b in BARS:
            m = S.plastic_mV(E, b, period=p); x, dx = S.plastic_MeV(m, b, period=p); assert (np.diff(m) > 0).all() and np.allclose(x, E, rtol=3e-4) and (dx / x > .025).all() and (dx / x < .13).all(), (p, b, (dx / x).max())

#: computed with the unpatched file of commit 65973094: (mV of a 5 MeV electron, MeV at the trigger edge)
OLD = {'A1': (197.90115442451577, 3.066865293274238), 'A2': (207.45627336227565, 2.9150192534210184), 'B1': (369.93883412407877, 1.6657482070594416), 'B2': (295.0188042760062, 2.395283027715135), 'C1': (365.90092341364465, 2.1159119890851517), 'C2': (316.4898314595764, 2.375677058709693), 'D1': (228.71825265313674, 2.7730688541332356), 'D2': (305.37143095156574, 2.1377832349507115)}

def test_old_mode():
    """X17_SCINT_CAL=old gives the numbers of the code before this change, and needs no run"""
    S.use('old')
    try:
        for b, (mv, mev) in OLD.items(): assert np.allclose([S.plastic_mV(5., b), S.plastic_MeV(S.edge(b), b)[0]], [mv, mev], rtol=1e-12, atol=0), b
        S.triggers(np.ones((4, 2)), np.ones((4, 4)), 'D', np.random.default_rng(1), run=145)
    finally: S.use('tube')

if __name__ == '__main__':
    for n, f in list(globals().items()):
        if n.startswith('test_'): f(); print(n, 'ok')
