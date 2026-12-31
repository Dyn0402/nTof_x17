"""export_beam.py -- data/beam.json: neutrons per ms, resonance peaks and heights, monitor by period, scan over the direction of EAR1, late low-energy pulses.
Run with the repo's .venv and WORK_DATA. Reads ear2_beam/flux.py, holistic2/roles/protons/drift.csv, holistic7/axes_page/scan.csv and the work folder holistic3/flight."""
import json, os, sys, numpy as np, pandas as pd
sys.dont_write_bytecode = True
H = os.path.dirname(os.path.abspath(__file__)); N = os.path.dirname(H); R = os.path.dirname(os.path.dirname(N)); sys.path.insert(0, R)
W = os.environ.get('WORK_DATA', '/media/ucla/work') + '/ntof_pass2/'; r4 = lambda a: [float(f'{v:.4g}') for v in np.asarray(a, float)]
from ear2_beam import flux
O = {}
# 1. neutrons per ms against arrival time, flux file ends at 1 meV = 44.6 ms, 19.5 m for time -> energy
n, e = flux.per_pulse(); Et = lambda t: (72.2985 * 19.5 / (t * 1e3)) ** 2
def between(a, b): lo, hi = Et(b), Et(a); w = np.clip(np.log(np.minimum(e[1:], hi) / np.maximum(e[:-1], lo)) / np.log(e[1:] / e[:-1]), 0, 1); return float((n * w).sum())
T = np.geomspace(1, 44, 19); y = np.array([between(a, b) / (b - a) for a, b in zip(T[:-1], T[1:])]); er = np.array([.07 if Et(np.sqrt(a * b)) <= .1 else .06 for a, b in zip(T[:-1], T[1:])]) * y
print('3-16 ms %.3g, 8-76 ms %.3g, 1-20 ms %.3g' % (between(3, 16), between(8, 76), between(1, 20))); print({t: float('%.3g' % Et(t)) for t in (1, 2, 5, 8, 10, 16, 20, 40, 76)})
O['flux'] = dict(type='plot', h=340, aria='Neutrons per millisecond against arrival time', x=dict(min=1, max=50, log=True, ticks=[1, 2, 5, 10, 20, 50], label='time since the γ flash [ms]'), y=dict(min=50, max=2e6, log=True, ticks=[100, 1e4, 1e6], labels=['100', '10,000', '1,000,000'], label='neutrons per ms and per 7 × 10¹² protons'),
    series=[dict(type='band', edges=r4(T), lo=r4(y - er), hi=r4(y + er), name='error of 6 to 7 %', color='b12'), dict(type='steps', edges=r4(T), y=r4(y), name='neutrons in the beam', color='b12'), dict(type='vline', x=3.75, label='0.14 eV', dash=True, color='ink3'), dict(type='vline', x=8.86, label='0.025 eV', dash=True, color='ink3', dy=18)])
# 2. resonance peaks in the plastics (3He run 224570) and the manganese dip of the silicon monitor
os.chdir(W + 'holistic3/flight'); sys.path.insert(0, '.'); import silifit as S, brfit as B
yy = S.H4[:, :, 1:5, :, 14:].sum((0, 1, 2, 4))
def spec(T_, v, m, b, col, lab, ymin, ymax, xl): return dict(type='plot', h=280, aria=lab, x=dict(min=float(T_[0]), max=float(T_[-1]), label=xl), y=dict(min=ymin, max=ymax, label='counts / smooth curve'), series=[dict(type='points', name='measured', color='ink2', r=3, x=r4(T_), y=r4(v / b), e=r4(np.sqrt(v) / b)), dict(type='line', name='fit', color=col, x=r4(T_), y=r4(m / b)), dict(type='hline', y=1, color='ink3', dash=True)])
Y, TE = B.load(['224570'], 'PSS', 3, 13); q, er, c2, nd, T_, v, m, b = B.one(Y, TE, B.W[0]); print('Br', q[0], c2, nd); O['bromine'] = spec(T_, v, m, b, 'cap', 'Bromine peak in the plastic scintillators', .97, 1.21, 'time since the γ flash [µs]')
q, er, c2, nd, T_, v, m, b = S.one(yy, *S.D[0]); print('Mn', q[:2], c2, nd); O['manganese'] = spec(T_, v, m, b, 'open', 'Manganese dip in the silicon monitor', .72, 1.03, 'time since the γ flash [µs]')
# 3. heights: roles/flight/FINDINGS.txt, tables A1, A1b, A4, A5
L = [('Bromine, 35.8 eV', 19.641, .010, 19.645), ('Bromine, 53.7 eV', 19.644, .010, 19.650), ('Bromine, 101 eV', 19.683, .010, 19.668), ('Bromine, 135.5 eV', 19.659, .010, 19.669), ('Bromine, 239 eV', 19.673, .010, 19.663), ('Bromine, 318 eV', 19.625, .012, 19.686)]
rows = [dict(name=a, v=round((h + g) / 2, 4), lo=min(h, g), hi=max(h, g), color='cap', label=f'{(h + g) / 2:.3f} m', tip=f'{a}\nrun 224570: {h} m\nrun 224672: {g} m\nthe bar joins the two runs') for a, h, _, g in L]
rows += [dict(name='Aluminium of the capsule, 5.9 keV', v=19.746, lo=19.716, hi=19.776, color='A', label='19.746 ± 0.030 m'), dict(name='Aluminium of a second target', v=19.696, lo=19.686, hi=19.706, color='ink3', open=True, label='19.696 ± 0.010 m'), dict(name='Manganese of a second target', v=19.739, lo=19.690, hi=19.788, color='ink3', open=True, label='19.739 ± 0.049 m')]
O['heights'] = dict(type='rows', aria='Height from every resonance', lab=245, ref=19.65, x=dict(min=19.45, max=19.95, ticks=[19.5, 19.6, 19.7, 19.8, 19.9], label='height above the centre of the spallation target [m]'), rows=rows)
# 4. silicon monitor per proton, by period (error = scatter of the runs / sqrt(runs), at least the counting error)
D = pd.read_csv(N + '/holistic2/roles/protons/drift.csv'); se = np.maximum(D.rms_run_N / np.sqrt(D.runs), D.eN); X = np.arange(len(D)); print(D[['ep_', 'runs', 'N', 'rms_run_N']].round(4).to_string())
O['stability'] = dict(type='plot', h=300, aria='Silicon monitor per proton by period', x=dict(min=-.5, max=len(D) - .5, ticks=X.tolist(), labels=[s.replace('Jul', 'July').replace('-', '–') .lstrip('0').replace('–0', '–') for s in D.ep_], label='period in 2026'), y=dict(min=.985, max=1.015, ticks=[.985, .99, .995, 1, 1.005, 1.01, 1.015], label='neutrons per proton, relative to the mean'),
    series=[dict(type='hline', y=1, color='ink3', dash=True), dict(type='points', name='all energies up to 100 eV', color='b12', x=X.tolist(), y=r4(D.N), e=r4(se), dx=-4), dict(type='points', name='thermal, 10 to 100 meV', color='cap', open=True, x=X.tolist(), y=r4(D.th), e=r4(se), dx=5)])
# 5. scan over the direction of the EAR1 beam
q = pd.read_csv(N + '/holistic7/axes_page/scan.csv').sort_values('ear1'); a = q['sum'] - q['sum'].min(); no = q[['c_shape', 'c_pos', 'c_b12']].sum(axis=1); no = no - no.min(); print('best', q.ear1[a.idxmin()], 'near 322', float(np.interp(322, q.ear1, a)), float(np.interp(322, q.ear1, no)), 'near 90', float(np.interp(90, q.ear1, a)), float(np.interp(90, q.ear1, no)))
x = np.r_[q.ear1.iloc[-1] - 360, q.ear1, q.ear1.iloc[0] + 360]; w = lambda s: r4(np.r_[s.iloc[-1], s, s.iloc[0]])
O['scan'] = dict(type='plot', h=330, aria='Agreement of the data with every direction of the EAR1 beam', x=dict(min=0, max=360, ticks=[0, 90, 180, 270, 360], labels=['north', 'east', 'south', 'west', 'north'], label='assumed direction of the EAR1 beam, seen from above'), y=dict(min=0, max=18, label='χ² above the best direction'),
    series=[dict(type='vband', x0=319, x1=325, color='cap'), dict(type='vline', x=322, label='maps', color='cap'), dict(type='vline', x=90, label='used until December', color='ink3', dash=True), dict(type='line', name='all four measurements', color='b12', x=r4(x), y=w(a), table=True), dict(type='line', name='without the number of captures', color='open', dash=True, x=r4(x), y=w(no), table=True)])
# 6. pulses of 1-2.5 MeV, data / Geant4 relative to 5-7 ms: role ref5a, refit.log, lines "low corrected"
E = [1.008, 1.6, 2.5, 3.6, 5, 7, 9, 11, 14, 20]; F = {'no target': ('ink2', [1.16, 1.19, 1.18, 1.27, 1.33, 1.22, 1.05, .98, .89]), 'B₄C disc': ('B', [1.25, 1.29, 1.25, 1.54, 1.72, 1.66, 1.53, 1.48, 1.24]), '³He capsule': ('b12', [1.19, 1.22, 1.20, 1.37, 1.38, 1.27, 1.17, 1.03, .90])}; xm = np.sqrt(np.array(E[1:]) * E[:-1])
O['late'] = dict(type='plot', h=310, aria='Low-energy pulses, data divided by simulation against time', x=dict(min=1, max=20, log=True, ticks=[1, 2, 5, 10, 20], label='time since the γ flash [ms]'), y=dict(min=.5, max=1.2, label='data / Geant4, equal to 1 at 5–7 ms'),
    series=[dict(type='hline', y=1, color='ink3', dash=True)] + [dict(type='points', name=k, color=c, x=r4(xm * (1 + .02 * j)), y=r4(np.array(v) / v[4]), open=j == 1) for j, (k, (c, v)) in enumerate(F.items())])
json.dump(O, open(H + '/data/beam.json', 'w'), ensure_ascii=False, indent=0); print(list(O), os.path.getsize(H + '/data/beam.json'))
