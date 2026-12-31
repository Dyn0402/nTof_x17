"""export_gain.py -- numbers behind the section "Gain and beam history" -> data/gain.json, results/gain.json.
Reads the output of round 9, role gainmem ($WORK_DATA/ntof_pass2/holistic9/gainmem: gain_time.csv, gain_model.csv, gain_fold.csv, fit.json, spot84.json, factor.json; scripts build, ser, env, t4, final, spot, fac)."""
import json, os
import numpy as np, pandas as pd
H = os.path.dirname(os.path.abspath(__file__)); W = os.environ.get('WORK_DATA', '/media/ucla/work') + '/ntof_pass2/holistic9/gainmem/'
r = lambda x, k=4: [float(f'{v:.{k}g}') for v in np.asarray(x, float)]
pc = lambda x: 100 * (np.exp(np.asarray(x, float)) - 1)
T0 = pd.Timestamp('2026-07-27').timestamp()   # local midnight, times below are local
day = lambda u: (np.asarray(u, float) + 7200 - T0) / 86400 + 27
ticks = list(range(27, 42, 2)); labels = [f'{d} July' if d < 32 else f'{d - 31} Aug' for d in ticks]
L = pd.read_csv(W + 'gain_time.csv'); M = pd.read_csv(W + 'gain_model.csv'); F = pd.read_csv(W + 'gain_fold.csv'); D = {}
M = M[(day(M.u) > 27.3) & (day(M.u) < 41.4)]
for a in 'ACD':
    s = []
    for sm, n, c in (('on', '¹²B electrons, beam on', a), ('off', 'muons, beam off', 'cosm')):
        z = L[(L.arm == a) & (L.smp == sm)]; s.append(dict(type='points', name=n, color=c, x=r(day(z.u), 5), y=r(pc(z.g), 3), e=r(100 * np.exp(z.g) * z.e, 2), open=sm == 'off'))
    s.append(dict(type='line', name='model driven by the protons', color='ink', x=r(day(M.u), 5), y=r(pc(M[a]), 3)))
    D[f'time_{a}'] = dict(type='plot', h=260, aria=f'gain of chamber {a} against time', x=dict(min=27, max=41.5, ticks=ticks, labels=labels, label='local time, 2026'), y=dict(min=-32, max=8, unit='%', label='gain change against a rested chamber [%]'), series=s)
for sm, k, mx, lab in (('off', 'rest', 22, 'hours after the beam stops'), ('on', 'load', 14, 'hours after the beam is back')):
    s = []
    for j, a in enumerate('ACD'):
        z = F[(F.arm == a) & (F.smp == sm)]; s += [dict(type='points', name=f'chamber {a}', color=a, x=r(z.h), y=r(pc(z.g), 3), e=r(100 * np.exp(z.g) * z.e, 2), dx=2 * j - 2), dict(type='line', name=f'model {a}', color=a, x=r(z.h), y=r(pc(z.m), 3))]
    D[k] = dict(type='plot', h=320, aria='gain against ' + lab, x=dict(min=0, max=mx, unit='h', label=lab), y=dict(min=-28, max=5, unit='%', label='gain change [%]'), series=s)
S = json.load(open(W + 'spot84.json')); s = []
for j, a in enumerate('ACD'):
    z = pd.DataFrame({k: S[a][k] for k in ('t', 'm', 'e', 'n')}); z = z[z.n > 9000].sort_values('t'); s.append(dict(type='points', name=f'{a} ({"x" if a != "D" else "z"})', color=a, x=r(day(z.t), 5), y=r(z.m, 3), e=r(z.e, 2), dx=3 * j - 3))
D['spot'] = dict(type='plot', h=280, aria='centre of the 12B image per run', x=dict(min=27, max=41.5, ticks=ticks, labels=labels, label='local time, 2026'), y=dict(min=-.8, max=.8, unit='mm', label='centre of the ¹²B image minus its mean [mm]'), series=[dict(type='hline', y=0)] + s)
json.dump(D, open(H + '/data/gain.json', 'w'), ensure_ascii=False, separators=(',', ':'))
O = json.load(open(W + 'fit.json')); q = {a: O[a] for a in 'ACD'}
drop = lambda a: (100 * (1 - np.exp(-q[a]['v'][6])), 100 * (1 - np.exp(-q[a]['lo'][6])), 100 * (1 - np.exp(-q[a]['hi'][6])))
txt = ', '.join('%.0f %% (%.0f–%.0f) in %s' % (*drop(a), a) for a in 'ACD'); tt = ', '.join('%.0f h (%.0f–%.0f) in %s' % (q[a]['v'][1], q[a]['lo'][1], q[a]['hi'][1], a) for a in 'ACD'); tc = ', '.join('%.1f h in %s' % (q[a]['v'][7], a) for a in 'ACD')
src = 'rerun/ntof/results_page/export_gain.py'; K = dict(kind='measured', refereed=False, source=src)
RES = [dict(id='gain-drop', quantity='Loss of gas gain after many hours of beam, against a rested chamber', value=txt, status='info', anchor='gain-seen', **K),
       dict(id='gain-rest', quantity='Time constant of the recovery without beam', value=tt, status='info', anchor='gain-model', **K),
       dict(id='gain-load', quantity='Time constant of the loss with full beam', value=tc, compare='faster than the recovery, as for a surface that charges up', status='info', anchor='gain-model', **K),
       dict(id='gain-corr', quantity='Corrected charge of the ¹²B electrons while the gain changes by 7–8 %', value='constant within 0.2 %', compare='constant', status='agrees', anchor='gain-use', **K),
       dict(id='gain-offset', quantity='¹²B electrons in the beam against muons in the first two hours after it, same place and angle (A, C)', value='about 22 % less charge', compare='nearly equal expected', status='open', anchor='gain-open', **K),
       dict(id='gain-spot', quantity='Run-to-run movement of the centre of the ¹²B image, 95 % limit', value='< 0.15 mm (A), < 0.09 mm (C), < 0.16 mm (D)', compare='no movement', status='info', anchor='gain-spot', **K)]
# results/gain.json holds the refereed values of holistic9/roles/refgain (2026-12-31); RES has the first analysis and is not written; print(txt, '|', tt, '|', tc)
