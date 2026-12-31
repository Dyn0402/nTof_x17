"""export_captures.py -- data/captures.json. Tracks and ratios from holistic8/verify/w (chain rerun on the live-time tables of 30 December); data of the early pulses from holistic8/soft.
Early pulses, Geant4: ROOM1231 (Geant4 11.4.1) with measured capture photons, holistic10/gamma10/hard_time.csv; the shape of the missing part still uses the old simulation. Expected captures: holistic7 x BOUND.
Run with the repo's .venv, WORK_DATA and PYTHONPATH = repo."""
import json, os, sys, numpy as np, pandas as pd
BOUND = np.array([1.045, 1.058, 1.039, 1.043, 1.044, 1.049])   # captures of holistic7 / ROOM1231 per bin of the ratio (3-5 ... 14-16 ms); exit window and air not counted, they are in the flux file (holistic10/refroom10)
sys.dont_write_bytecode = True; sys.argv = ['x']
H = os.path.dirname(os.path.abspath(__file__)); W = os.environ.get('WORK_DATA', '/media/ucla/work') + '/ntof_pass2/'; V = W + 'holistic8/verify/w/'; r4 = lambda a: [float(f'{v:.4g}') for v in np.asarray(a, float)]
O = {}
# 1. tracks that point at the capsule, split into captures and 12B (parasitic pulses)
q = pd.read_csv(V + 'rates.csv').query("half=='all' and sel=='pt' and cls=='par' and lo>=3 and hi<=40")
for a in 'AC':
    z = q[q.arm == a]; x = np.sqrt(z.lo * z.hi); e = np.hypot(z.ecap, z.scap); k = (z.hi <= 18).to_numpy()
    O['tracks_' + a] = dict(type='plot', h=320, aria=f'Tracks from the capsule in chamber {a}', x=dict(min=3, max=40, log=True, ticks=[3, 5, 10, 20, 40], label='time since the γ flash [ms]'), y=dict(min=.01, max=1.5, log=True, ticks=[.01, .1, 1], label='tracks per ms and pulse'),
        series=[dict(type='points', name='all tracks', color='ink2', open=True, x=r4(x), y=r4(z.rate), e=r4(z.err)), dict(type='line', name='¹²B decays and the constant part', color='b12', x=r4(x), y=r4(z.late), table=True), dict(type='points', name='captures', color='cap', x=r4(x[k]), y=r4(z.cap[k]), e=r4(e[k]))])
    print(a, z[['lo', 'rate', 'late', 'cap', 'share']].round(3).head(13).T.to_string())
# 2. data / Geant4 per bin
C = pd.read_csv(V + 'comb.csv').set_index('case'); K = ['3', '5', '8', '10', '12', '14']; X = np.arange(6); P, S = C.loc['+ SiMon shape  (PRIMARY)'], C.loc['parasitic, SiMon']; g = lambda s, p: r4(np.array([s[p + k] for k in K]) * BOUND)
n = pd.read_csv(os.path.dirname(H) + '/holistic7/roles/absnum/final_caps.csv').query("case=='turned'").al.to_numpy(); print('captures', n.round(0), n.sum(), 'weighted mean', (np.array(g(P, 'r')) * n).sum() / n.sum(), 'p', P.p, S.p, C.p.round(3).to_dict())
O['ratio'] = dict(type='plot', h=340, aria='Capture tracks, data divided by Geant4', x=dict(min=-.5, max=5.5, ticks=X.tolist(), labels=['3–5', '5–8', '8–10', '10–12', '12–14', '14–16'], label='time since the γ flash [ms]'), y=dict(min=0, max=1.7, ticks=[0, .5, 1, 1.5], label='capture tracks, data / Geant4'),
    series=[dict(type='hline', y=1, color='ink'), dict(type='points', name='all pulses', color='cap', x=X.tolist(), y=g(P, 'r'), e=g(P, 'e'), dx=-5), dict(type='points', name='parasitic pulses only', color='ink2', open=True, x=X.tolist(), y=g(S, 'r'), e=g(S, 'e'), dx=7)])
# 3. early hard pulses, data / Geant4 against time
os.chdir(W + 'holistic8/soft'); sys.path.insert(0, '.'); import unf as U
HT = pd.read_csv(W + 'holistic10/gamma10/hard_time.csv'); Z = U.Z; T = np.load('x_224353.npz')['TE'][:10]; xm = np.sqrt(T[1:] * T[:-1]); PN = [('none', 'no target', 'ink2'), ('B4C', 'B₄C disc', 'B'), ('3He', '³He capsule', 'b12')]; s = []; sh = []
for j, (p, nm, c) in enumerate(PN):
    e = 'E_3He' if p == '3He' else 'E_none'; i = [9, 10]; d = Z['d_' + p][:, i].sum(1); v = Z['v_' + p][:, i].sum(1); G = (Z['g_' + p] + Z['g_' + e])[:, :, i].sum((0, 2)); gv = (Z['gv_' + p] + Z['gv_' + e])[:, :, i].sum((0, 2)); print(p, 'old simulation', d.sum() / G.sum()); q = HT[HT.target == p]; r = q.ratio.to_numpy(); print(p, q.data.sum(), q.g4.sum(), q.data.sum() / q.g4.sum())
    s.append(dict(type='points', name=nm, color=c, open=j == 1, x=r4(xm * (1 + .02 * (j - 1))), y=r4(r), e=r4(q.err)))
    y, h, sg, k, _ = U.setup(p); m = y - .9 * h; f = m[9:11].sum(); sh.append(dict(type='points', name='missing part, ' + nm, color=c, open=j == 1, x=[float(a) for a in range(6)], y=r4(m[6:12] / f), e=r4(sg[6:12] / f), dx=(j - 1) * 7)); print(p, 'missing', f)
O['hard'] = dict(type='plot', h=340, aria='Pulses of 3 to 7 MeV, data divided by Geant4', x=dict(min=1, max=20, log=True, ticks=[1, 2, 5, 10, 20], label='time since the γ flash [ms]'), y=dict(min=0, max=4, ticks=[0, 1, 2, 3, 4], label='pulses of 3 to 7 MeV, data / Geant4'), series=[dict(type='hline', y=1, color='ink')] + s)
# 4. energy shape of the missing part and of the captures of two elements
el = []
for z, nm, c in ((17, 'captures on chlorine', 'cap'), (26, 'captures on iron', 'open')): q = U.SE[z] @ U.RS['wall']['R']; el.append(dict(type='line', name=nm, color=c, dash=z == 26, x=[float(a) for a in range(6)], y=r4(q[6:12] / q[9:11].sum()), table=True))
O['shape'] = dict(type='plot', h=340, aria='Energy shape of the missing pulses', x=dict(min=-.4, max=5.4, ticks=list(range(6)), labels=['1–1.75', '1.75–2.5', '2.5–3', '3–5', '5–7', '7–9'], label='energy in a plastic bar [MeV]'), y=dict(min=0, max=2, ticks=[0, .5, 1, 1.5, 2], label='pulses per missing pulse of 3 to 7 MeV'), series=el + sh)
# 5. main ratios: holistic10/gamma10 (bars: statistics, energy scale, 5 % photon energies), plates/FINDINGS2 for May
O['summary'] = dict(type='rows', aria='Early hard pulses, data divided by Geant4', lab=250, ref=1, x=dict(min=.8, max=7, log=True, ticks=[1, 2, 3, 5], label='pulses of 3 to 7 MeV, data / Geant4 (May: above 3 MeV)'), rows=[dict(name='No target', v=1.86, lo=1.71, hi=2.01, color='limit', label='1.86'), dict(name='B₄C disc', v=2.09, lo=1.93, hi=2.25, color='limit', label='2.09'), dict(name='³He capsule', v=2.62, lo=2.48, hi=2.76, color='limit', label='2.62'), dict(name='May 2026, empty capsule', v=4.4, lo=3.0, hi=6.1, color='open', open=True, label='4.4 (3.0 to 6.1)')])
json.dump(O, open(H + '/data/captures.json', 'w'), ensure_ascii=False, indent=0); print(list(O), os.path.getsize(H + '/data/captures.json'))
