"""export_flash.py -- tables behind the section "Gamma flash" -> data/flash.json.
Reads ntof_gamma_flash (budget, time profile, charge per run, gain recovery), the round 9 work folder holistic9/flashbeam (final.json: simulated charge with the turned beam; run_final.csv: charge per run with a quiet base line),
the round 8 result on November 2025 (holistic8/nov25/FINDINGS.txt, typed in below), pass 2 efficiency (r5) and the scintillator recovery tables."""
import datetime as dt, json, os
import numpy as np, pandas as pd
H = os.path.dirname(os.path.abspath(__file__)); R = os.path.abspath(H + '/../../..'); G = R + '/ntof_gamma_flash/'; W = os.environ.get('WORK_DATA', '/media/ucla/work') + '/ntof_pass2/'
r = lambda x, k=4: [None if not np.isfinite(v) else float(f'{v:.{k}g}') for v in np.asarray(x, float)]
D0 = dt.datetime(2026, 7, 1); day = lambda s: np.array([(dt.datetime.fromisoformat(str(x)[:19]) - D0).total_seconds() / 86400 + 1 for x in s])
OUT = {}
# 1. charge per proton, run by run
T = pd.read_csv(W + 'holistic9/flashbeam/run_final.csv'); T['q'] = T.new; T['t'] = [str(x)[:19] for x in pd.to_datetime(T.t + 7200, unit='s')]; s = []   # local time
for a in 'ABCD':
    q = T[T.det == a]; m = q.q.median(); print(a, 'median %.1f nC per 1e12 p, rms/median %.3f, runs %d' % (m, q.q.std() / m, len(q)))
    s.append(dict(type='points', name='chamber ' + a, color=a, x=r(day(q.t), 5), y=r(q.q)))
OUT['charge_run'] = dict(type='plot', h=320, aria='flash charge per proton per run', x=dict(min=24, max=42, ticks=[25, 28, 31, 34, 37, 40], labels=['25 Jul', '28 Jul', '31 Jul', '3 Aug', '6 Aug', '9 Aug'], label='date in 2026'),
    y=dict(min=8, max=120, log=True, ticks=[10, 15, 20, 30, 50, 80], label='supply charge per flash [nC per 10¹² protons]'), series=s + [dict(type='vline', x=round(35 + 8.75 / 24, 3), label='lead shielding removed', dy=12)])
# 2. what is in the beam
C = pd.read_csv(G + 'charge_configs/results/comparison_ratios_combined.csv'); C = C[~C.comparison.str.contains('per pulse')]; print(C[['cfg', 'comparison', 'ratio', 'ratio_lo', 'ratio_hi']].to_string())
g = lambda c, k: C[C.cfg.str.startswith(c) & C.comparison.str.startswith(k)].iloc[0]
rows = [dict(name=n, v=float(f'{v:.3g}'), lo=float(f'{lo:.3g}'), hi=float(f'{hi:.3g}'), color=c, label=f'{v:.2f}') for n, v, lo, hi, c in (
    ('³He capsule, July', *g('3He (run_43-45)', 'a_')[['ratio', 'ratio_lo', 'ratio_hi']], 'A'), ('³He capsule, November', 1.61, 1.57, 1.65, 'A'), ('empty capsule, November', 1.48, 1.44, 1.52, 'D'),
    ('lead disc, November', 1.02, .99, 1.05, 'ink3'), ('gold foil, November', .98, .95, 1.01, 'ink3'))]
OUT['targets'] = dict(type='rows', lab=190, ref=1, x=dict(min=.8, max=2.4, ticks=[.8, 1, 1.2, 1.5, 2, 2.4], label='flash charge per proton, relative to the same chambers with no target'), rows=rows)
rows = [dict(name=n, v=float(f'{q.ratio:.3g}'), lo=float(f'{q.ratio_lo:.3g}'), hi=float(f'{q.ratio_hi:.3g}'), color=c, label=f'{q.ratio:.2f}') for n, q, c in (
    ('MArEx target / ³He capsule', g('Marex (run_32', ''), 'D'), ('B₄C disc / ³He capsule', g('B4C', ''), 'C'), ('20 mm lead in the beam / without', g('Pb in', ''), 'ink'), ('shielding removed / in place', g('lead removed', ''), 'ink3'))]
OUT['changes'] = dict(type='rows', lab=230, ref=1, x=dict(min=.6, max=1.25, ticks=[.6, .7, .8, .9, 1, 1.1, 1.2], label='ratio of the flash charge per proton'), rows=rows)
# 3. measured and simulated charge
L = json.load(open(W + 'holistic9/refflash/final_ref.json')); mr = {'none': (11, 32), 'B4C': (17, 41), '3He': (21, 50)}; rows = []
for t, n in (('none', 'no target'), ('B4C', 'B₄C disc'), ('3He', '³He capsule')):
    q = L[dict(none='none', B4C='b4c').get(t, 'he')]; m, md, sg = q['sim'], q['meas'][0], q['stat'] / q['sim']; print(n, 'measured %.1f simulated %.1f ratio %.2f' % (md, m, m / md))
    rows += [dict(name=n + ', measured', v=float(f'{md:.3g}'), lo=mr[t][0], hi=mr[t][1], color='ink', label=f'{md:.0f}'), dict(name=n + ', simulated', v=float(f'{m:.3g}'), lo=float(f'{m * (1 - sg):.3g}'), hi=float(f'{m * (1 + sg):.3g}'), color='limit', open=True, label=f'{m:.1f}')]
OUT['budget'] = dict(type='rows', lab=190, x=dict(min=0, max=55, ticks=[0, 10, 20, 30, 40, 50], label='electrons freed in the drift gas per chamber and large pulse [10⁶]'), rows=rows)
# 4. arrival time
P = json.load(open(G + 'synthesis/results/time_profile.json')); k = ['-60_50', '50_400', '400_1500', '1500_18000']; ed = [0, 1, 2, 3, 4]
f = lambda n: [100 * P[n][q] if q in P[n] else 100 * P[n]['fractions'][q] for q in k]; print('time', f('measured_rho4_self_gamma'), f('direct_capsule'))
o = [f(n) for n in P if n.startswith('measured')]; lo, hi = np.min(o, 0), np.max(o, 0)
OUT['time'] = dict(type='plot', h=290, aria='arrival time of the flash charge', x=dict(min=0, max=4, ticks=[.5, 1.5, 2.5, 3.5], labels=['before 50 ns', '50–400 ns', '0.4–1.5 µs', '1.5–18 µs'], label='arrival after the photons'), y=dict(min=0, max=90, ticks=[0, 20, 40, 60, 80], label='share of the flash charge [%]'),
    series=[dict(type='bars', name='measured, chamber A', color='A', edges=ed, y=r(f('measured_rho4_self_gamma'), 3)), dict(type='points', name='simulated', color='limit', open=True, r=5, x=[.5, 1.5, 2.5, 3.5], y=r(f('direct_capsule'), 3))])
# 5. recovery: gain ratio large / small pulses
s = []
for a in 'ACD':
    q = pd.read_csv(G + f'gain_recovery/results/q_vs_t_{a}.csv'); q = q[(q.pt == 'ded') & (q.t_mid > (25 if a == 'D' else 10))]; s.append(dict(type='points', name='chamber ' + a, color=a, x=r(q.t_mid), y=r(q.R_ded_over_par), e=r(q.R_err)))
OUT['gain'] = dict(type='plot', h=280, aria='gain after large pulses relative to small pulses', x=dict(min=10, max=80, log=True, ticks=[10, 15, 20, 30, 50, 80], unit='ms', label='time since the γ flash [ms]'), y=dict(min=.92, max=1.01, ticks=[.92, .94, .96, .98, 1], label='gain after a large pulse / after a small pulse'), series=s + [dict(type='hline', y=1, dash=True, label='no difference')])
# 6. scintillators: probability to find the pulse of a minimum-ionising particle
M = pd.read_csv('/media/dylan/data/x17/scint_stack/recovery/early/mip_eff.csv')
for cl, nm in (('ded', 'scint_ded'), ('par', 'scint_par')):
    s = []
    for fa, n, c in (('PSS', 'plastic bars', 'D'), ('WAL', 'SiPM walls, one end', 'C')):
        q = M[(M.fam == fa) & (M.cls == cl) & (M.t_us <= 40)]; s.append(dict(type='line', name=n, color=c, width=2.4, x=r(q.t_us), y=r(100 * q.mip_eff_found), table=True)); b = q[q.mip_eff_found < .9].t_us.max(); print(cl, n, 'last bin below 90 %%: %.2f us' % b)
    OUT[nm] = dict(type='plot', h=280, aria='share of pulses found after the flash', x=dict(min=.1, max=40, log=True, ticks=[.1, .3, 1, 3, 10, 30], unit='µs', label='time since the γ flash [µs]'), y=dict(min=0, max=105, ticks=[0, 25, 50, 75, 100], label='pulses found [%]'), series=s + [dict(type='hline', y=90, dash=True)])
json.dump(OUT, open(H + '/data/flash.json', 'w'), separators=(',', ':'), ensure_ascii=False)
