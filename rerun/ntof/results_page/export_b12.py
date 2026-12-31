"""export_b12.py -- charts of the section "12B electrons" -> data/b12.json
rate:   emulated triggers per ms (holistic/yields, 41 production runs), split with the fit of holistic/yields/model.py; 8Li is a fixed part from the refereed 8Li/12B = 0.18 (round 8).
decay:  the referee's fit of the half-life (holistic4/ref4c/h4b.py from 20 ms, exported by ../overview_2026-12-27/export_b12_new.py time).
spec:   plastic spectrum 40-74 ms, energy scale of 29 December (../overview_2026-12-27/export_b12_new.py spec).
The rows (half-life, targets, yield) are typed from the FINDINGS files named next to them.
Run with X17_W_STRIP=35.1 PYTHONPATH=<repo>, WORK_DATA set."""
import json, os, sys
import numpy as np
sys.dont_write_bytecode = True
H = os.path.dirname(os.path.abspath(__file__)); W = os.environ.get('WORK_DATA', '/media/ucla/work') + '/ntof_pass2/holistic/yields/'
r = lambda a, k=4: [None if not np.isfinite(v) else float(f'{v:.{k}g}') for v in np.asarray(a, float).ravel()]
J = lambda n: json.load(open(f'{H}/../overview_2026-12-27/data/{n}.json')); D = {}
# 1. trigger rate
os.chdir(W); sys.path.insert(0, W)
import model as M
b, w = M.b, M.w; y, e, Q, nb = M.hist(lambda T: np.ones(len(T), bool), None, b, None); y, e = y / Q, e / Q; cos = M.COS * w * 1e-3 * nb / Q
IDX = 1.116e-3    # 8Li decays: ms-rate per nominal pulse and Hz of A8, own and earlier pulses (holistic2/ref_life windows: sum of exp(-age/1.21 s) over the windows / protons)
n12 = 87.
for _ in range(6):
    li = .18 * .95 * n12 / 1.21 * IDX * w; B = M.fit(y, e, cos + li)[0]; x, A = B[2], B[3]; n12 = x[2]
cap, b12 = A[:, :2] @ x[:2], A[:, 2] * x[2]; late = b[:-1] >= 25; S = lambda v: v[late].sum() / y[late].sum()
print('triggers per nominal pulse: 12B %.1f, captures %.1f, 8Li rate %.4f per ms; chi2 %.0f' % (n12, cap.sum(), (li / w)[0], B[0])); print('shares after 25 ms: 12B %.3f cosmics %.3f 8Li %.3f captures %.3f; sum %.3f' % (S(b12), S(cos), S(li), S(cap), S(b12 + cos + li + cap)))
for lo, hi in ((1, 8), (8, 12), (12, 16), (16, 25), (25, 76)): k = (b[:-1] >= lo) & (b[1:] <= hi + 1); print(f'{lo}-{hi} ms: 12B share {b12[k].sum() / y[k].sum():.3f}')
L = lambda n, c, v, **k: dict(type='line', name=n, color=c, x=r(M.m), y=r(v / w), table=True, **k)
D['rate'] = dict(type='plot', h=430, aria='Trigger rate against time since the flash with its four parts', x=dict(min=1, max=80, log=True, ticks=[1, 2, 5, 10, 20, 50], label='time since the γ flash [ms]'), y=dict(min=.01, max=70, log=True, label='triggers per ms and nominal pulse'),
    series=[dict(type='points', name='data', color='ink', x=r(M.m), y=r(y / w), e=r(e / w, 2), r=3.2), L('¹²B decays', 'b12', b12), L('neutron captures', 'cap', cap), L('cosmic muons', 'cosm', cos), L('⁸Li decays', 'D', li, dash=True), dict(type='line', name='sum of the four', color='open', width=1.5, x=r(M.m), y=r((b12 + cap + cos + li) / w))])
# 2. decay curve and residual background
q = J('iso_b12'); t = np.array(q['t']); k = t < 79; k8 = [i for i, v in enumerate(q['t']) if v >= 14]
P = lambda n, c, X, Y, E=None, **a: dict(type='points', name=n, color=c, x=r(X), y=r(Y), **({'e': r(E, 2)} if E is not None else {}), r=3, **a)
D['decay'] = dict(type='plot', h=430, aria='Decay curve of the triggers of 3.3 to 7.5 MeV', x=dict(min=14, max=80, label='time since the γ flash [ms]'), y=dict(min=8, max=5000, log=True, label='triggers per ms and 1000 nominal pulses'),
    series=[P('all triggers of 3.3 to 7.5 MeV', 'ink', [q['t'][i] for i in k8], [q['L'][i] for i in k8], [q['L_e'][i] for i in k8]), P('after subtraction of captures and constants', 'b12', q['tf'], q['sub'], q['sub_e']),
            dict(type='line', name='exponential of the fit, half-life 20.25 ms', color='b12', x=q['tf'], y=r(q['b12'])), dict(type='line', name='captures, measured with low-energy pairs', color='cap', x=q['tf'], y=r(q['cap'])), dict(type='line', name='cosmic muons and ⁸Li', color='cosm', x=q['tf'], y=r(np.broadcast_to(q['const'], len(q['tf']))))])
h_ = np.diff(q['tf']); s, se, m = (np.array(q[i], float) for i in ('sub', 'sub_e', 'b12')); print('decay: tau', q['tau'], 'T1/2', q['tau'] * np.log(2), 'chi2 of points', (((s - m) / se)**2).sum(), len(s))
# 3. half-life by method. Sources: holistic4/ref4c/FINDINGS.txt claim 4, holistic4/halflife/FINDINGS.txt (power law, energy and time), holistic8/refli8 section 6 (chamber tracks with the right live time; error from holistic2/lifetime); 20.52: holistic9/life9/FINDINGS.txt
l2 = np.log(2); R = lambda n, tau, e_, lab=None, c='b12', **a: dict(name=n, v=round(tau * l2, 2), lo=round((tau - e_) * l2, 2), hi=round((tau + e_) * l2, 2), label=lab or f'{tau * l2:.2f} ± {e_ * l2:.2f} ms', color=c, **a)
D['halflife'] = dict(type='rows', lab=300, aria='Half-life from several methods', x=dict(min=19.4, max=21.4, label='half-life [ms], line: evaluated value 20.20 ms'), ref=20.20,
    rows=[{'name': 'Adopted: new levels, fit of the referee', 'v': 20.4, 'lo': 20.2, 'hi': 20.6, 'label': '20.40 ± 0.20 ms', 'color': 'ink'}, {'name': 'New background levels, first fit', 'v': 20.52, 'lo': 20.29, 'hi': 20.75, 'label': '20.52 ± 0.23 ms', 'color': 'b12'}, {'name': 'Before, old background levels', 'v': 20.25, 'lo': 20.04, 'hi': 20.46, 'label': '20.25 ± 0.21 ms', 'color': 'b12'}, R('Same data, tail as a power law', 29.72, .33, open=True), R('Fit in energy and time', 29.20, .40, open=True), R('Tracks in chambers A and C', 29.02, .5, open=True)])
# 4. spectrum
q = J('b12_spec'); E = q['E']; d, s = np.array(q['data']), np.array(q['sim']); wd = np.diff(E); hi = np.array(E[:-1]) >= 8; print('above 8 MeV per nominal pulse: data %.2f +- %.2f, simulation %.2f' % ((d * wd)[hi].sum(), np.sqrt(((np.array(q['err']) * wd)[hi]**2).sum()), (s * wd)[hi].sum())); c = (np.array(E[1:]) + E[:-1]) / 2
D['spec'] = dict(type='plot', h=400, aria='Energy spectrum of the late triggers against simulated 12B decays', x=dict(min=3, max=13.5, label='energy in the plastic scintillator [MeV]'), y=dict(min=.005, max=80, log=True, label='triggers per MeV and nominal pulse'),
    series=[dict(type='vband', x0=7.72, x1=13.5, color='ink3', label='above every γ of aluminium'), dict(type='steps', name='simulated ¹²B decays', color='b12', edges=E, y=r(s)), dict(type='steps', name='part of it made outside the capsule', color='unrel', edges=E, y=r(q['outside']), dash=True), dict(type='points', name='data, 40 to 74 ms', color='ink', x=r(c), xe=r(wd / 2), y=r(d), e=r(q['err'], 2))])
# 5. targets: holistic/yields/cfgsplit.csv (B4C, 3He + lead 17 July), no target 12B: holistic3/xs/nosheet/targets.py 0.186 +- 0.014 (six bars, single gains)
import csv
C = {v['cfg']: v for v in csv.DictReader(open(W + 'cfgsplit.csv'))}; g = lambda n, a, e_: (float(C[n][a]), float(C[n][e_])); rows = []
for n, a, e_, c, lab in (('³He, same days', *g('3He 17-21 Jul', 'x_12B', 'ex'), 'b12', '¹²B'), ('³He, same days', *g('3He 17-21 Jul', 'R_capture', 'eR'), 'cap', 'captures'), ('³He + 2 cm of lead', *g('Pb filter b', 'x_12B', 'ex'), 'b12', '¹²B'), ('³He + 2 cm of lead', *g('Pb filter b', 'R_capture', 'eR'), 'cap', 'captures'), ('B₄C disc', *g('B4C', 'x_12B', 'ex'), 'b12', '¹²B'), ('B₄C disc', *g('B4C', 'R_capture', 'eR'), 'cap', 'captures'), ('No target', .186, .014, 'b12', '¹²B'), ('No target', *g('no target', 'R_capture', 'eR'), 'cap', 'captures')):
    rows.append(dict(name=f'{n}: {lab}', v=round(a, 3), lo=round(a - e_, 3), hi=round(a + e_, 3), label=f'{a:.2f} ± {max(e_, .005):.2f}', color=c, group=lab))
D['targets'] = dict(type='rows', lab=230, rh=30, aria='12B and captures for four set-ups relative to the main 3He runs', x=dict(min=0, max=1.15, label='rate per proton, relative to the main ³He runs'), groups=[dict(name='¹²B part', color='b12'), dict(name='capture part, 4 to 20 ms', color='cap')], rows=rows)
# 6. yield: holistic7/absnum/FINDINGS.txt and holistic8/ref7/FINDINGS.txt
V = lambda n, v, lo, hi, **k: dict(name=n, v=v, lo=lo, hi=hi, label=f'{v:.2f} ({lo:.2f} to {hi:.2f})', color='b12', **k)
D['yield'] = dict(type='rows', lab=230, aria='Measured over predicted 12B yield', x=dict(min=.5, max=2.1, label='¹²B decays, measured / predicted'), ref=1, rows=[V('³He capsule', 1.24, .93, 1.64), V('B₄C disc', 1.08, .80, 1.45)])
json.dump(D, open(H + '/data/b12.json', 'w'), separators=(',', ':'), ensure_ascii=False); print(list(D), os.path.getsize(H + '/data/b12.json'))
