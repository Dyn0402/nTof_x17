"""export_cosmics.py -- tables behind the section "Cosmic muons" -> data/cosmics.json.
Reads ntof_cosmics/results, the round 8 muon tables (holistic8/pointing/mu.parquet, holistic8/refpoint/mup.parquet, ib.parquet), the stopped muons of round 2 (holistic2/lifetime) and the trigger rate of the overview page."""
import json, os, sys
import numpy as np, pandas as pd
H = os.path.dirname(os.path.abspath(__file__)); R = os.path.abspath(H + '/../../..'); W = os.environ.get('WORK_DATA', '/media/ucla/work') + '/'; P2 = W + 'ntof_pass2/'; Q = R + '/ntof_cosmics/results/'
sys.dont_write_bytecode = True; sys.path.insert(0, P2 + 'holistic8/refpoint'); from lib import r68, gfit
r = lambda x, k=4: [None if not np.isfinite(v) else float(f'{v:.{k}g}') for v in np.asarray(x, float)]
OUT = {}
c = pd.read_csv(Q + 'cosmic_runs.csv'); p = c[c.run.str[4:].astype(int) >= 79] if c.run.dtype == object else c[c.run >= 79]; print('runs', len(c), 'production', len(p), 'hours %.1f events %.0f' % (p.hours.sum(), p.events.sum()), 'mean rate %.1f' % (p.events.sum() / p.hours.sum() / 3600))
# 1. angle error: both chambers clean in the other chamber, as refpoint/r1.py (other chamber within 50 mrad, other view within 60, which gives the quoted 14.0 and 16.4)
m = pd.read_parquet(P2 + 'holistic8/refpoint/mup.parquet'); ed = np.arange(-80, 80.1, 4); s = []; res = {}
for a, b in (('A', 'C'), ('C', 'A')):
    q = m[(m['rx' + b].abs() < 50) & (m['ry' + b].abs() < 50) & (m['ry' + a].abs() < 60)]; x = q['rx' + a]; x = x[abs(x) < 100]; res[a] = q
    h = np.histogram(x - x.median(), ed)[0]; print(a, 'pairs', len(q), 'half width 68 %% %.1f mrad' % r68(x), 'core', gfit(x, 100)); s.append(dict(type='steps', name=f'chamber {a}', color=a, edges=r(ed), y=r(100 * h / len(x))))
OUT['angle'] = dict(type='plot', h=290, aria='angle of the chamber minus angle of the muon line', x=dict(min=-80, max=80, unit='mrad', label='angle in the chamber minus angle of the line [mrad]'), y=dict(min=0, max=None, label='share of the muons per 4 mrad [%]'), series=s); OUT['angle']['y']['max'] = float(np.ceil(max(max(k['y']) for k in s) * 1.1))
te = np.array([0, .05, .1, .15, .2, .25, .3, .35, .4, .45, .5]); s = []; rng = np.random.default_rng(1)
for a in 'AC':
    y, e = [], []
    for lo, hi in zip(te[:-1], te[1:]):
        x = res[a]; x = x.loc[x.lx.abs().between(lo, hi), 'rx' + a].to_numpy(); x = x[abs(x) < 100]; y.append(r68(x)); e.append(np.std([r68(rng.choice(x, len(x))) for _ in range(60)]))
    print(a, np.round(y, 1)); s.append(dict(type='points', name=f'chamber {a}, measured', color=a, x=r((te[:-1] + te[1:]) / 2), y=r(y, 3), e=r(e, 2)))
OUT['angle_tan'] = dict(type='plot', h=290, aria='angle error against slope', x=dict(min=0, max=.5, ticks=[0, .1, .2, .3, .4, .5], label='slope of the muon in x, |tan θ|'), y=dict(min=0, max=32, ticks=[0, 10, 20, 30], label='angle error, 68 % half width [mrad]'),
    series=s + [dict(type='hline', y=11.2, dash=True, color='A', label='A simulated, all slopes: 11.2'), dict(type='hline', y=8.7, dash=True, color='C'), dict(type='text', x=.5, y=5.6, anchor='end', text='C simulated, all slopes: 8.7')])
OUT['errors'] = dict(type='rows', lab=230, x=dict(min=0, max=20, ticks=[0, 5, 10, 15, 20], label='angle error in x, 68 % half width [mrad]'), rows=[dict(name=n, v=v, lo=v - e, hi=v + e, color=k, open=o, label=l) for n, v, e, k, o, l in (
    ('A, beam off', 14.0, .1, 'A', False, '14.0'), ('A, during beam runs', 13.6, .6, 'A', False, '13.6 ± 0.6'), ('A, simulated', 11.2, 0, 'A', True, '11.2'), ('C, beam off', 16.4, .1, 'C', False, '16.4'), ('C, during beam runs', 15.8, .7, 'C', False, '15.8 ± 0.7'), ('C, simulated', 8.7, 0, 'C', True, '8.7'))])
# 2. effect of the angle map: median residual against the place in the chamber, before and after
d = pd.read_parquet(P2 + 'holistic8/pointing/mu.parquet'); xe = np.arange(-200, 201, 25.)
for a in 'AC':
    sg = np.sign(np.corrcoef(d['tanx' + a], d.tl)[0, 1]); aft = 1e3 * d['rx' + a]; bef = aft + 1e3 * sg * (d['tanx_nomap' + a] - d['tanx' + a]); s = []
    for y, n, k, o in ((bef, 'before the angle map', 'ink3', True), (aft, 'after the angle map', a, False)):
        g = [y[d['x_local' + a].between(lo, hi)] for lo, hi in zip(xe[:-1], xe[1:])]; v = [q.median() for q in g]; e = [1.25 * r68(q) / np.sqrt(len(q)) for q in g]; print(a, n, 'spread of the medians %.1f mrad' % np.std(v), np.round(v, 1)); s.append(dict(type='points', name=n, color=k, open=o, x=r((xe[:-1] + xe[1:]) / 2), y=r(v, 3), e=r(e, 2)))
    OUT['map' + a] = dict(type='plot', h=270, aria='angle offset against place', x=dict(min=-200, max=200, ticks=[-200, -100, 0, 100, 200], unit='mm', label='place across the chamber, x [mm]'), y=dict(min=-70, max=70, ticks=[-60, -40, -20, 0, 20, 40, 60], label='typical angle offset [mrad]'), series=s + [dict(type='hline', y=0, dash=True)])
# 3. arrival time: walls A and C, offsets and pulse-height terms of the fit removed (ac_tof_beamoff.py)
sys.path.insert(0, R); import ntof_cosmics.ac_tof_beamoff as AT
b = pd.read_parquet(W + 'nTof_x17/ac_tof/beamoff_coinc.parquet'); X = AT.design(b); X = X[0] if isinstance(X, tuple) else X; f = np.array(json.load(open(Q + 'ac_tof/beamoff_meta.json'))['fit_walls_all']); y = (b.tA - b.tC).to_numpy() - f[0] - np.asarray(X) @ f[5:]
cd = AT.centred_d(b); dA, dC = (cd if isinstance(cd, tuple) else (cd[:, 0], cd[:, 1])); dd = np.asarray(dC - dA); ed = np.arange(-6, 6.01, .4); s = []
for k, n, co in ((dd > 4, 'muon higher in A', 'A'), (dd < -4, 'muon higher in C', 'C')):
    h = np.histogram(y[k], ed)[0]; print(n, k.sum(), 'median %.2f ns' % np.median(y[k])); s.append(dict(type='steps', name=n, color=co, edges=r(ed), y=h.tolist()))
OUT['tof'] = dict(type='plot', h=290, aria='time in A minus time in C', x=dict(min=-6, max=6, ticks=[-6, -4, -2, 0, 2, 4, 6], unit='ns', label='time in wall A minus time in wall C [ns]'), y=dict(min=0, max=float(10 * np.ceil(max(max(k['y']) for k in s) / 9)), label='muons per 0.4 ns'), series=s + [dict(type='vline', x=0, label='')])
# 4. stopped muons
L = P2 + 'holistic2/lifetime/'; Pm = np.load(L + 'mu2.npz')['P']; g = Pm[(Pm[:, 1] == Pm[:, 2]) & (Pm[:, 4] >= 100) & (Pm[:, 5] >= 150), 3] / 1e3; M = pd.read_csv(L + 'mu2.csv'); q = M[(M.stop == 'same bar') & (M.a1 == 100) & (M.a2 == 150) & (M.lo == 600)].iloc[0]
ed = np.r_[np.arange(.6, 10, .8), np.arange(10.2, 45, 4.9)]; h = np.histogram(g, ed)[0]; w = np.diff(ed); fl = (h.sum() - q.decays) / w.sum(); t = np.linspace(.6, 20, 120); A = q.decays / q.tau / (np.exp(-.6 / q.tau) - np.exp(-ed[-1] / q.tau)); print('tau %.2f +- %.2f, decays %.0f of %.0f, flat %.2f per us' % (q.tau, q.err, q.decays, q.n, fl))
k = ed[:-1] < 20; OUT['stopped'] = dict(type='plot', h=300, aria='time between the muon and the second pulse', x=dict(min=0, max=20, unit='µs', label='time from the first to the second pulse in the same bar [µs]'), y=dict(min=.8, max=200, log=True, ticks=[1, 3, 10, 30, 100], label='pairs of pulses per µs'),
    series=[dict(type='line', name='fit: decay and flat background', color='limit', x=r(t), y=r(A * np.exp(-t / q.tau) + fl)), dict(type='line', name='flat background', color='ink3', dash=True, x=[.6, 20], y=r([fl, fl])), dict(type='points', name='measured', color='ink', x=r(((ed[:-1] + ed[1:]) / 2)[k]), y=r((h / w)[k]), e=r((np.sqrt(h) / w)[k]))])
# 5. rate of A-C muons against the zenith angle
Z = json.load(open(Q + 'ac_rate/summary.json')); ed = np.array(Z['zen_bins']); o = np.array(Z['observed']['zen_hist'], float); e = np.array(Z['expected']['zen_hist_hz']); n = len(ed) - 1; e = e[:n]; o = o[:n]; print('hist lengths', len(o), len(e), 'sum', o.sum(), e.sum())
sc = o.sum() / e.sum(); OUT['zenith'] = dict(type='plot', h=290, aria='direction of the muons', x=dict(min=55, max=90, ticks=[55, 60, 65, 70, 75, 80, 85, 90], unit='°', label='angle from the vertical [°]'), y=dict(min=0, max=850, label='muons per 2.5° in 21.8 h'),
    series=[dict(type='steps', name='expected shape, scaled to the number seen', color='limit', edges=r(ed[2:]), y=r(e[2:] * sc)), dict(type='points', name='measured, run_149', color='A', x=r(((ed[:-1] + ed[1:]) / 2)[2:]), y=r(o[2:]), e=r(np.sqrt(o[2:])))])
# 6. share of cosmics in the triggers
D = json.load(open(R + '/rerun/ntof/overview_2026-12-27/data/rate.json')); a = {k: np.array(D[k], float) for k in ('lo', 'hi', 't', 'data', 'err', 'cos')}; w = a['hi'] - a['lo']
for lo in (1, 10, 25, 40, 60): k = a['lo'] >= lo; print('from %d ms: cosmics %.2f %% of the triggers; per pulse all %.1f cosmic %.2f' % (lo, 100 * (a['cos'] * w)[k].sum() / (a['data'] * w)[k].sum(), (a['data'] * w)[k].sum(), (a['cos'] * w)[k].sum()))
OUT['share'] = dict(type='plot', h=310, aria='trigger rate after the flash and the part from cosmics', x=dict(min=1, max=80, log=True, ticks=[1, 2, 3, 5, 10, 20, 40, 80], unit='ms', label='time since the γ flash [ms]'), y=dict(min=.01, max=100, log=True, ticks=[.01, .1, 1, 10, 100], label='triggers per ms and per pulse of 7×10¹² protons'),
    series=[dict(type='points', name='all triggers during beam', color='ink', x=r(a['t']), y=r(a['data']), e=r(a['err'], 3)), dict(type='line', name='cosmic triggers, measured with the beam off', color='cosm', width=2.6, x=[1, 76], y=r([a['cos'][0], a['cos'][-1]]))])
json.dump(OUT, open(H + '/data/cosmics.json', 'w'), separators=(',', ':'), ensure_ascii=False)
