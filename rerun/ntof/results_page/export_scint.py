"""export_scint.py -- tables behind the section "Scintillators" -> data/scint.json. Prints the numbers quoted in the text.
Needs the repo on PYTHONPATH and WORK_DATA. Reads ntof_pass2/ana_r5/scint_stack (A, C, D), ntof_arm_b (arm B, liquids with muons), ntof_calorimetry/scint_cal_tables, holistic4 response and pwall, ntof_sipm_aging."""
import json, os
import numpy as np, pandas as pd
from ntof_calorimetry import scint_cal as sc
H = os.path.dirname(os.path.abspath(__file__)); R = os.path.abspath(H + '/../../..'); W = os.environ.get('WORK_DATA', '/media/ucla/work') + '/'; ST = W + 'ntof_pass2/ana_r5/scint_stack/ana/'; SB = W + 'ntof_arm_b/scint/ana/'
r = lambda x, k=4: [None if not np.isfinite(v) else float(f'{v:.{k}g}') for v in np.asarray(x, float)]
OUT = {}; tab = lambda n, a: pd.read_parquet((SB if a == 'B' else ST) + f'{n}_{a}.parquet'); BARS = ['A1', 'A2', 'B1', 'B2', 'C1', 'C2', 'D1', 'D2']

def maps():
    for a in 'ABCD':
        m = tab('gain_map', a); e = tab('eff_map', a); f = tab('eff', a); f = f[f['sample'] == 'unbiased'].set_index('probe'); print(a, 'wall %.3f +- %.3f  plastic %.3f +- %.3f' % (f.eff['wany'], f.err['wany'], f.eff['pm'], f.err['pm']))
        for l, nm, h in (('wall_full', 'wall_', 232), ('plas_full', 'plas_', 156)):
            q = m[(m.layer == l) & (m['sample'] == 'all_late') & (m.n >= 100) & m.med.notna()]; v = q.med / q.med.median(); print('  ', l, 'cells', len(q), 'cell 5-95 %', np.quantile(v, [.05, .95]).round(3), 'rms %.3f' % v.std())
            OUT[nm + a] = dict(type='heat', h=300 if h > 200 else 250, aria=f'response map {l} arm {a}', x=dict(min=-232, max=232, ticks=[-200, -100, 0, 100, 200], label='horizontal position [mm]'), y=dict(min=-h, max=h, ticks=[-200, -100, 0, 100, 200] if h > 200 else [-100, 0, 100], label='height [mm]'),
                m=dict(l=52), cells=[[*r([x - 12.5, x + 12.5, y - 12.5, y + 12.5]), round(float(z), 3)] for x, y, z in zip(q.x, q.y, v)], min=.75, max=1.25, map='div', label='pulse height / median of the arm')

def liquid():
    m = pd.read_csv(W + 'ntof_arm_b/ntof_muon_eff_like_for_like.csv')
    for a in 'ABCD':
        q = m[(m.arm == a) & (m.n >= 8)]; t = m[m.arm == a]; k, n = t.fired.sum(), t.n.sum(); print('liquid', a, k, n, '%.3f +- %.3f' % (k / n, (k / n * (1 - k / n) / n) ** .5), 'cells', len(q))
        OUT['liq_' + a] = dict(type='heat', h=300, aria=f'muon efficiency map of the liquid cell of arm {a}', x=dict(min=-232, max=232, ticks=[-200, -100, 0, 100, 200], label='horizontal position [mm]'), y=dict(min=-232, max=232, ticks=[-200, -100, 0, 100, 200], label='height [mm]'), m=dict(l=52),
            cells=[[-225 + 75 * i, -150 + 75 * i, -225 + 75 * j, -150 + 75 * j, round(100 * f / c, 1)] for i, j, c, f in zip(q.i, q.j, q.n, q.fired)], min=0, max=100, map='seq', label='share of muons seen by the cell [%]')

def plastic():
    E = np.r_[np.arange(.5, 11.01, .5)]; s = []
    for b, c, d in (('A1', 'A', 0), ('B2', 'B', 1), ('B1', 'B', 0), ('C2', 'C', 1), ('C1', 'C', 0), ('D2', 'D', 1), ('D1', 'D', 0)):
        y = np.array([sc.plastic_mV(e, b, period='prod') for e in E], float) / E; s.append(dict(type='line', name='bar ' + b, color=c, dash=bool(d), table=True, x=r(E), y=r(100 * y / y[0])))
    OUT['compress'] = dict(type='plot', h=330, aria='pulse height per MeV against energy', x=dict(min=0, max=11, ticks=[0, 2, 4, 6, 8, 10], unit='', label='energy deposited by an electron [MeV]'), y=dict(min=50, max=105, unit='%', label='pulse height per MeV, relative to 0.5 MeV'), series=s)
    print('compression at 3, 7, 10.5 MeV', {q['name']: [q['y'][i] for i in (5, 13, 20)] for q in s})
    m = pd.read_csv(R + '/rerun/ntof/holistic4/roles/response/muon_final.csv'); m = m[(m.ws == 1.0) & (m.E < 16)]; s = []
    for w, n, c, o in (('linear', 'straight-line scale', 'ink3', True), ('tube', 'scale with the response law', 'A', False)):
        q = m[(m.which == w) & (m.q == 50)].set_index('bar').loc[BARS]; s.append(dict(type='points', name=n, color=c, open=o, dx=-5 if o else 5, x=list(range(1, 9)), y=r(q.ratio), e=r(q.err, 2)))
        z = m[m.which == w]; print('muon ratio', w, 'mean %.3f rms %.3f' % (z.ratio.mean(), z.ratio.std()), 'E range', z.E.min(), z.E.max(), len(z))
    OUT['muons'] = dict(type='plot', h=300, aria='muon energy in the plastics against Geant4', x=dict(min=.5, max=8.5, ticks=list(range(1, 9)), labels=BARS, label='plastic bar'), y=dict(min=.75, max=1.1, label='median muon energy, data / Geant4'), series=[dict(type='hline', y=1, color='ink3', dash=True)] + s)
    t = pd.read_csv(R + '/ntof_calorimetry/scint_cal_tables/edges_tube.csv').set_index('ch').loc[BARS]; print(t[['edge_MeV_e', 'err', 'e10', 'e90']].round(3))
    OUT['edges'] = dict(type='rows', x=dict(min=0, max=5, unit='', label='electron energy in the bar [MeV]'), lab=90, rows=[dict(name='bar ' + b, v=round(q.edge_MeV_e, 3), lo=round(q.e10, 3), hi=round(q.e90, 3), label=f'{q.edge_MeV_e:.2f} ± {q.err:.2f} MeV', color=b[0], tip=f'bar {b}\nhalf of the pulses pass at {q.edge_MeV_e:.2f} ± {q.err:.2f} MeV\n10 % at {q.e10:.2f} MeV, 90 % at {q.e90:.2f} MeV') for b, q in t.iterrows()])

def share():
    p = pd.read_csv(R + '/rerun/ntof/holistic4/roles/pwall/pfit.csv'); p = p[p.win == 'w40']; ed = [3, 3.6, 4.4, 5.5, 7, 9]; s = []
    for a in 'ABCD':
        q = p[(p.arm == a) & p.E.isin(['3-3.6', '3.6-4.4', '4.4-5.5', '5.5-7', '7-9'])]; s.append(dict(type='points', name='arm ' + a, color=a, dx={'A': -6, 'B': -2, 'C': 2, 'D': 6}[a], x=[3.3, 4, 4.95, 6.25, 8], y=r(100 * q.P45), e=r(100 * q.e45, 2)))
    OUT['share'] = dict(type='plot', h=310, aria='share of plastic pulses with a wall pulse', x=dict(min=3, max=9, unit='', ticks=[3, 4, 5, 6, 7, 8, 9], label='energy of the plastic pulse [MeV]'), y=dict(min=0, max=90, unit='%', label='plastic pulses with a pulse in the wall, 45 to 78 ms'), series=s)
    c = pd.read_csv(R + '/rerun/ntof/holistic4/roles/pwall/cross_cmp.csv'); w = 1 / c.e_r ** 2; print(c[['tag', 'probe', 'n', 'ratio', 'e_r']], 'mean', (w * c.ratio).sum() / w.sum())
    OUT['cross'] = dict(type='rows', x=dict(min=.85, max=1.1, label='wall signal probability, data / Geant4'), ref=1, lab=230, rows=[dict(name=f'{q.tag} to {q.probe}: {q.ratio:.3f} ± {q.e_r:.3f}', v=round(q.ratio, 3), lo=round(q.ratio - q.e_r, 3), hi=round(q.ratio + q.e_r, 3), color=q.probe) for q in c.itertuples()])

def ageing():
    F = W + 'ntof_sipm_aging/figures/'; d = pd.read_csv(F + 'noise_dose.walls.csv'); s = []
    for a in 'ABCD':
        q = d[d.arm == a].sort_values('phi'); q = q.assign(b=np.floor(q.phi / .06)).groupby('b')[['phi', 'excess']].mean(); s.append(dict(type='points', name='wall ' + a, color=a, r=3, x=r(q.phi), y=r(q.excess)))
    OUT['dark'] = dict(type='plot', h=310, aria='dark noise against protons', x=dict(min=0, max=4.5, label='protons delivered since the start of the beam time [10¹⁸]'), y=dict(min=0, max=.6, label='noise variance above the electronics [mV²]'), series=s, table=False)
    c = pd.read_csv(F + 'change_per_channel.csv'); c = c[c.channel.notna() & c.quantity.astype(str).str.startswith('end')]; s = []; print(len(c), 'SiPMs', c.bars_change_24d.median())
    for i, a in enumerate('ABCD'):
        q = c[c.arm == a].sort_values('channel'); s.append(dict(type='points', name='wall ' + a, color=a, x=[8 * i + int(k) for k in q.channel], y=r(q.bars_change_24d), e=r(q.bars_err, 2), tips=[f'wall {a}, SiPM {int(k)}\n{v:.1f} ± {e:.1f} % in 24 days' for k, v, e in zip(q.channel, q.bars_change_24d, q.bars_err)]))
    OUT['signal'] = dict(type='plot', h=300, aria='change of the signal of each SiPM', x=dict(min=0, max=33, ticks=[4.5, 12.5, 20.5, 28.5], labels=['wall A', 'wall B', 'wall C', 'wall D'], label='the eight photosensors of each wall'), y=dict(min=-18, max=6, unit='%', ticks=[-15, -10, -5, 0, 5], label='change of the pulse height in 24 days'), series=[dict(type='hline', y=0, color='ink3')] + s)

def position():
    for a in 'ABCD':
        q = tab('wallpos_res', a); q = q[q.by == 'all'].set_index('est'); print('position along the bars', a, q[['n', 'sigma', 'bias']].round(1).to_dict('index'))

for f in (maps, liquid, plastic, share, ageing, position): f()
json.dump(OUT, open(H + '/data/scint.json', 'w'), ensure_ascii=False, separators=(',', ':')); print({k: len(json.dumps(v)) for k, v in OUT.items()})
