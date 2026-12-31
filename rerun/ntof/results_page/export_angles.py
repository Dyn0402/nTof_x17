"""export_angles.py -- tables behind the section "Do muon angles hold for electrons?" -> data/angles.json.
Reads the tables of role colbias (round 9): holistic9/colbias/cols.csv (5 mm columns), g1_C.csv and g1_D.csv (digitised electrons on the dead strips), b1.csv (missing width before and after a correction)."""
import json, os
import numpy as np, pandas as pd
H = os.path.dirname(os.path.abspath(__file__)); W = os.environ.get('WORK_DATA', '/media/ucla/work') + '/ntof_pass2/holistic9/colbias/'
r = lambda x: [None if not np.isfinite(v) else float(f'{v:.4g}') for v in np.asarray(x, float)]
c = pd.read_csv(W + 'cols.csv'); b = pd.read_csv(W + 'b1.csv'); OUT = {}; LEV = dict(A=249.1, C=230.1)
q = c[(c.arm == 'C') & c.x.between(-60, 95) & c.data.notna() & (c.n > 1000)]
OUT['muons'] = dict(type='plot', h=300, aria='Shift of electrons and muons by column in chamber C', x=dict(min=-62, max=97, unit='mm', label='position on chamber C, x [mm]'), y=dict(min=-60, max=40, unit='mrad', label='median angle shift [mrad]'),
    series=[dict(type='vband', x0=8, x1=54, label='dead strips'), dict(type='hline', y=0), dict(type='points', name='¹²B electrons, against a straight line from the capsule', color='b12', x=r(q.x), y=r(-1e3 * q.data / LEV['C'])), dict(type='points', name='cosmic muons, against the line of both chambers', color='cosm', open=True, x=r(q.x), y=r(q.mu), e=r(q.emu))])
def hole(a, x, y):
    g = pd.read_csv(W + f'g1_{a}.csv'); m = (g.lo + g.hi) / 2; k = g.nreco >= 15; g = g.where(k)
    return dict(type='plot', h=290, aria=f'Miss distance next to the dead strips of chamber {a}', x=dict(min=x[0], max=x[1], unit='mm', label=f'position on chamber {a}, x [mm]'), y=dict(min=y[0], max=y[1], unit='mm', label='median distance from the capsule centre [mm]'),
        series=[dict(type='hline', y=0), dict(type='line', name='data', color=a, x=r(m), y=r(g.data)), dict(type='points', name='simulated, reconstructed track', color='ink', x=r(m), y=r(g.med), e=r(g.emed)), dict(type='points', name='simulated, true track', color='limit', open=True, dx=5, x=r(m), y=r(g.medtrue))])
OUT['hole_C'] = hole('C', (0, 60), (-15, 20))
g = pd.read_csv(W + 'g1_C.csv'); OUT['found'] = dict(type='plot', h=250, aria='Share of electrons found next to the dead strips of chamber C', x=dict(min=0, max=60, unit='mm', label='position on chamber C, x [mm]'), y=dict(min=0, max=110, unit='%', label='tracks found [% of the true ones]'),
    series=[dict(type='points', name='simulated electrons', color='C', x=r((g.lo + g.hi) / 2), y=r(100 * g.ratio), e=r(100 * np.sqrt(np.maximum(g.nreco, 1)) / g.ntrue))])
if os.path.exists(W + 'g1_D.csv'): OUT['hole_D'] = hole('D', (-25, 65), (-15, 25))
for a in 'AC':
    q = c[(c.arm == a) & c.x.between(-95, 95)]; q = q[~q.x.between(6, 56)] if a == 'C' else q
    OUT['slope_' + a] = dict(type='plot', h=270, aria=f'Miss distance against position in chamber {a}', x=dict(min=-100, max=100, unit='mm', label=f'position on chamber {a}, x [mm]'), y=dict(min=-20, max=10, unit='mm', label='median distance from the capsule centre [mm]'),
        series=[dict(type='hline', y=0), dict(type='points', name='data', color=a, x=r(q.x), y=r(q.data)), dict(type='points', name='Geant4', color='ink2', open=True, x=r(q.x), y=r(q.sim), e=r(q.esim))])
rows = []
for a in 'ACD':
    z = b[(b.arm == a) & (b.area == 'clean')].iloc[0]
    for n, k, o in (('no correction', 'RP_odd', False), ('with a correction', 'RP_odd_corr', True)): rows.append(dict(name=f'{a}, {n}', v=round(float(z[k]), 2), lo=round(float(z[k]) - .25, 2), hi=round(float(z[k]) + .25, 2), label=f'{z[k]:.1f} mm', color=a, open=o))
OUT['rest'] = dict(type='rows', aria='Unexplained width with and without a correction', x=dict(min=0, max=6, unit='mm', label='unexplained width [mm]'), lab=170, rows=rows)
json.dump(OUT, open(H + '/data/angles.json', 'w'), ensure_ascii=False, separators=(',', ':')); print({k: len(json.dumps(v)) for k, v in OUT.items()})
