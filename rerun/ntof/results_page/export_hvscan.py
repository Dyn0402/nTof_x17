"""export_hvscan.py -- subsection "Response against voltage" of the section "Chambers": ADDS hv_* charts to data/chambers.json and chambers-r-hv* rows to results/chambers.json.
Run it after export_chambers.py, which writes data/chambers.json anew. Reads the tables of the role hvscan ($WORK_DATA/ntof_pass2/holistic9/hvscan: summary.csv, recov.csv, emu_table.csv, emu76_table.csv, gainA_emulated.csv)."""
import json, os
import numpy as np, pandas as pd
H = os.path.dirname(os.path.abspath(__file__)); D = os.environ.get('WORK_DATA', '/media/ucla/work') + '/ntof_pass2/holistic9/hvscan/'
r = lambda x, k=4: [None if not np.isfinite(v) else float(f'{v:.{k}g}') for v in np.asarray(x, float)]
S = pd.read_csv(D + 'summary.csv'); S = S[S.tag == 'loose']; E = pd.read_csv(D + 'emu_table.csv', index_col=[0, 1]); G = pd.read_csv(D + 'gainA_emulated.csv'); E7 = pd.read_csv(D + 'emu76_table.csv'); W = pd.read_csv(D + 'recov.csv')
X = dict(label='mesh voltage [V]'); OUT = {}
# efficiency.  Curve: the 560 V waveforms scaled down by the fitted gain slope of A
q = S[(S.grp == '161') & (S.ch == 'A') & (S.Vd == 700)]; se = []
for v, n, o in (('x', 'x view', False), ('y', 'y view', True)):
    a = q[q['view'] == v].sort_values('Vm'); g = G[(G['view'] == v) & (G.Vd == 700) & (G.q == 'q60') & (G.Vm >= 510)]; c = np.polyfit(g.Vm - 540, g.lng, 1, w=1 / g.err); V = np.arange(502, 561, 2.); e = E.xs(v, level=1).eff.sort_index()
    y = np.interp(np.polyval(c, V - 540), np.log(e.index.values), e.values)
    se.append(dict(type='line', name=f'{n}, 560 V signals scaled down', color='A' if v == 'x' else 'ink3', dash=v == 'y', x=r(V), y=r(y), table=False)); se.append(dict(type='points', name=n, color='A' if v == 'x' else 'ink3', open=o, x=r(a.Vm), y=r(a.eff), e=r(a.err_sc, 2), dx=-2 if v == 'x' else 2))
OUT['hv_eff_A'] = dict(type='plot', h=320, aria='share of triggers with a signal in chamber A against mesh voltage', x=dict(min=495, max=575, **X), y=dict(min=0, max=1, label='share of own triggers with a signal'), series=se + [dict(type='vline', x=540, label='production')])
se = []
for ch, v, Vd, n in (('C', 'y', (600, 700), 'chamber C'), ('D', 'y', (550, 650), 'chamber D')):
    a = S[(S.grp == '71-76') & (S.ch == ch) & (S['view'] == v) & S.Vd.isin(Vd)].groupby('Vm').apply(lambda m: pd.Series(dict(e=np.average(m.eff, weights=m.non), s=np.sqrt((m.err_sc**2 * m.non**2).sum()) / m.non.sum(), b=np.average(m.acc, weights=m.non))), include_groups=False); se.append(dict(type='points', name=n, color=ch, x=r(a.index), y=r(a.e), e=r(a.s, 2), dx=-3 if ch == 'C' else 3))
OUT['hv_eff_CD'] = dict(type='plot', h=320, aria='share of triggers with a signal in C and D against mesh voltage', x=dict(min=515, max=565, **X), y=dict(min=0, max=1, label='share of own triggers with a signal, y view'), series=se + [dict(type='vline', x=525, label='C'), dict(type='vline', x=520, label='D')])
# gain relative to 540 V
se = []; g = G[(G.q == 'q60') & (G.Vm >= 510)].copy(); g['w'] = 1 / g.err**2; a = g.groupby('Vm').apply(lambda m: pd.Series(dict(l=(m.lng * m.w).sum() / m.w.sum(), s=m.w.sum()**-.5)), include_groups=False); a.l -= a.l[540]
se.append(dict(type='points', name='chamber A', color='A', x=r(a.index), y=r(np.exp(a.l)), lo=r(np.exp(a.l - a.s)), hi=r(np.exp(a.l + a.s))))
T = []
for v in 'xy':
    e = E7[(E7.ch == 'C') & (E7['view'] == v)].sort_values('g'); m = S[(S.grp == '71-76') & (S.ch == 'C') & (S['view'] == v) & (S.Vm < 560)]; T.append(pd.DataFrame(dict(Vm=m.Vm, l=np.interp(m.lq60, np.log(e.q60), np.log(e.g)), s=np.hypot(m.lq60e, .08 / np.sqrt(m.k)))))
T = pd.concat(T); T['w'] = 1 / T.s**2; c = T.groupby('Vm').apply(lambda m: pd.Series(dict(l=(m.l * m.w).sum() / m.w.sum(), s=m.w.sum()**-.5)), include_groups=False); c.l -= c.l[540]
se.append(dict(type='points', name='chamber C', color='C', x=r(c.index), y=r(np.exp(c.l)), lo=r(np.exp(c.l - c.s)), hi=r(np.exp(c.l + c.s)), dx=4)); V = np.arange(505, 573, 4.)
se.append(dict(type='line', name='twice as large every 20 V', color='ink3', dash=True, x=r(V), y=r(2**((V - 540) / 20)), table=False))
OUT['hv_gain'] = dict(type='plot', h=320, aria='gas gain relative to 540 V against mesh voltage', x=dict(min=500, max=575, **X), y=dict(min=.25, max=4, log=True, ticks=[.25, .5, 1, 2, 4], label='gas gain, 1 at 540 V'), series=se)
# recovery
w = W[(W.run == 'run_161') & (W.ch == 'A')].copy(); a = w.groupby(['cls', 'Vm']).T50.agg(['mean', 'min', 'max']).reset_index(); se = []
for cl, n, o in (('ded', 'large pulses', False), ('par', 'small pulses', True)):
    m = a[(a.cls == cl) & (a['min'] > 0) & (a['max'] < 90)]; se.append(dict(type='points', name=n, color='A' if cl == 'ded' else 'ink3', open=o, x=r(m.Vm), y=r(m['mean'], 3), lo=r(m['min'], 3), hi=r(m['max'], 3)))
OUT['hv_recovery'] = dict(type='plot', h=320, aria='recovery time of chamber A against mesh voltage', x=dict(min=530, max=575, **X), y=dict(min=0, max=22, label='time until half of the strips work [ms]'), series=se + [dict(type='vline', x=540, label='production')])
f = H + '/data/chambers.json'; d = json.load(open(f)); d = {k: v for k, v in d.items() if not k.startswith('hv_')}; d.update(OUT); json.dump(d, open(f, 'w'), ensure_ascii=False, separators=(',', ':'))
src = 'rerun/ntof/results_page/export_hvscan.py (role hvscan, round 9)'; base = dict(status='info', kind='measured', refereed=False, source=src, anchor='chambers-voltage')
ROWS = [dict(id='chambers-r-hvgain', quantity='Growth of the gas gain with the mesh voltage (A and C)', value='twice as large every 20 ± 1 V', compare='true slope, corrected for signals lost under the threshold'),
        dict(id='chambers-r-hveff', quantity='Late triggers seen at the production voltage, relative to higher voltages (A, C, D)', value='0.98 ± 0.01, 0.95 ± 0.01, 0.93 ± 0.01', compare='A and C both views together, D y view'),
        dict(id='chambers-r-hvrec', quantity='Time until half of the strips of A work after a large pulse, x and y view', value='4.5 and 5.3 ms at 540 V', compare='8.3 and 10.7 ms at 550 V; 14.2 and 16.7 ms at 560 V')]
f = H + '/results/chambers.json'; R = [x for x in json.load(open(f)) if not x['id'].startswith('chambers-r-hv')]; R += [{**x, **base} for x in ROWS]; open(f, 'w').write('[\n' + ',\n'.join(json.dumps(x, ensure_ascii=False, separators=(',', ':')) for x in R) + '\n]\n')
print({k: len(json.dumps(v)) for k, v in OUT.items()}); print(a.round(1).to_string()); print(np.exp(c).round(3).to_string())
