"""export_chambers.py -- tables behind the section "Chambers" -> data/chambers.json. Prints the numbers quoted in the text.
Needs the repo on PYTHONPATH and WORK_DATA. Reads r5/cal, bdrift, ntof_pass1/vt, holistic8/refpoint, g4_sim, and the analysis view stage3_r5 (counts are cached in $WORK_DATA/ntof_pass2/holistic9/page2/scan.csv; delete it to count again, ~15 s)."""
import datetime as dt, glob, json, os, re
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
H = os.path.dirname(os.path.abspath(__file__)); R = os.path.abspath(H + '/../../..'); W = os.environ.get('WORK_DATA', '/media/ucla/work') + '/'; SC = W + 'ntof_pass2/holistic9/page2/scan.csv'
r = lambda x, k=4: [None if not np.isfinite(v) else float(f'{v:.{k}g}') for v in np.asarray(x, float)]
r68 = lambda x: (np.quantile(x, .84) - np.quantile(x, .16)) / 2
D0 = dt.datetime(2026, 7, 1).timestamp(); day = lambda t: (np.asarray(t, float) - D0) / 86400 + 1
OUT = {}; TT = dict(log=True, label='time since the γ flash [ms]')

TE = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 35, 40, 50, 60, 79.])
CO = ['run', 'arm', 'gated', 't_since_flash_ns', 'intensity_e10', 'wall_A', 'wall_B', 'wall_C', 'wall_D']
def count(f):
    d = pd.read_parquet(f, columns=CO)
    if d.intensity_e10.isna().all(): return None                         # sub-run without beam
    arm = d.arm.astype(str); ms = d.t_since_flash_ns.to_numpy(float) / 1e6; I = d.intensity_e10.to_numpy(float); g = d.gated.fillna(False).to_numpy(bool); o = []
    for a in 'ABCD':
        w = d['wall_' + a].fillna(False).to_numpy(bool)
        for c, ic in (('ded', I >= 600), ('par', (I < 600) & (I > 50))):
            b = (arm == a).to_numpy() & ic & g; h = lambda k: np.histogram(ms[k], TE)[0]; o.append(pd.DataFrame(dict(run=str(d.run.iloc[0]), arm=a, cls=c, lo=TE[:-1], hi=TE[1:], gated=h(b), nowall=h(b & ~w))))
    return pd.concat(o)

def count_chambers():
    with ProcessPoolExecutor(3) as ex: T = [t for t in ex.map(count, sorted(glob.glob(W + 'ntof_pass2/stage3_r5/*.parquet')), chunksize=4) if t is not None]
    os.makedirs(os.path.dirname(SC), exist_ok=True); pd.concat(T).to_csv(SC, index=False)

def early():
    E = pd.read_csv(R + '/rerun/ntof/pass2/r5/cal/early_efficiency.csv')
    for cl in ('ded', 'par'):
        s = []
        for a in 'ACD':
            q = E[(E.arm == a) & (E.cls == cl)].sort_values('lo'); print('eff', cl, a, [(f'{l:g}-{h:g}', round(e, 3), round(d, 3)) for l, h, e, d in zip(q.lo, q.hi, q.eff, q.err)])
            q = q[q.hi <= 40]; s.append(dict(type='points', name='chamber ' + a, color=a, r=3.5, dx=dict(A=-3, C=3, D=0)[a], x=r(np.sqrt(q.lo * q.hi)), y=r(100 * q.eff), e=r(100 * q.err)))
        OUT['eff_' + cl] = dict(type='plot', h=310, aria='tracking efficiency against time after the flash', x=dict(min=1, max=35, ticks=[1, 2, 3, 5, 10, 20, 30], **TT), y=dict(min=0, max=112, ticks=[0, 25, 50, 75, 100], unit='%', label='tracks found, relative to late times'), series=[dict(type='hline', y=100, dash=True, color='ink3')] + s)

def nowall():
    d = pd.read_csv(SC); print('gated tracks, all times'); print(d.groupby('arm').gated.sum(), d.gated.sum()); print('after 26 ms'); print(d[d.lo >= 26].groupby('arm').gated.sum(), 'runs', d.run.nunique())
    for cl in ('ded', 'par'):
        s = []
        for a in 'ACD':
            q = d[(d.arm == a) & (d.cls == cl) & (d.lo >= (18 if a == 'D' else 2)) & (d.lo < 60)].groupby(['lo', 'hi'])[['gated', 'nowall']].sum().reset_index(); q = q[q.gated > 300]; p = q.nowall / q.gated
            s.append(dict(type='points', name='chamber ' + a, color=a, r=3.5, dx=dict(A=-3, C=3, D=0)[a], x=r(np.sqrt(q.lo * q.hi)), y=r(100 * p), e=r(100 * np.sqrt(p * (1 - p) / q.gated), 2)))
        OUT['nowall_' + cl] = dict(type='plot', h=300, aria='share of tracks without a signal in the wall behind', x=dict(min=2, max=60, ticks=[2, 3, 5, 10, 20, 40], **TT), y=dict(min=.5, max=100, log=True, ticks=[.5, 1, 2, 5, 10, 20, 50, 100], unit='%', label='tracks without a wall signal behind them'), series=s)
    t = open(R + '/rerun/ntof/pass2/r5/check_r5.txt').read(); b = t[t.index('all, ded'):t.index('all, par')]; q = np.array([[float(v) for v in l.split()] for l in b.splitlines() if re.match(r'^\d', l)]); k = (q[:, 0] >= 18) & (q[:, 0] < 40)
    X = np.r_[q[:, 0], 74]; x = np.sqrt(X[:-1] * X[1:])[k]
    OUT['d_repair'] = dict(type='plot', h=290, aria='chamber D before and after the repair', x=dict(min=18, max=36, label='time since the γ flash [ms], large pulses'), y=dict(min=.8, max=100, log=True, ticks=[1, 2, 5, 10, 20, 50, 100], unit='%', label='tracks of chamber D without a wall signal behind them'),
        series=[dict(type='points', name='before the repair', color='ink3', open=True, x=r(x), y=r(100 * q[k, 2])), dict(type='points', name='after the repair', color='D', x=r(x), y=r(100 * q[k, 9]))]); print('D repair', list(zip(r(x), q[k, 2], q[k, 9])))

def noise():
    P = json.load(open(os.path.expanduser('~/PycharmProjects/dylan-cern-site/data/x17-pedestals.json'))); t = np.array([dt.datetime.fromisoformat(x).timestamp() for x in P['stamps']]); s = []
    for f in P['feus']:
        if f['view'] == 'x': s.append(dict(type='points', name='chamber ' + f['det'], color=f['det'], r=3, x=r(day(t), 5), y=r(f['res'])))
    print('noise step per readout board', [(q['label'], q['res_before'], q['res_after'], q['res_step'], q['cm_step']) for q in P['step']])
    OUT['noise'] = dict(type='plot', h=310, aria='channel noise against date', x=dict(min=1, max=42, ticks=[1, 5, 10, 15, 20, 25, 30, 35, 40], labels=['1 Jul', '5', '10', '15', '20', '25', '30', '4 Aug', '9'], label='date in 2026'), y=dict(min=0, max=13, label='noise of a channel after the common part is removed [ADC counts]'),
        series=[dict(type='vband', x0=26.75, x1=41.4, label='production runs')] + s + [dict(type='vline', x=23.56, label='', dash=True)])

def velocity():
    v = pd.read_parquet(W + 'ntof_pass1/vt/vt_smooth.parquet'); v = v[(v.trigger == 'beam') & v.v_obs.notna()]; g = pd.read_parquet(W + 'ntof_pass1/vt/vt_smooth_grid.parquet'); g = g[g.trigger == 'beam']; s = []
    for a in 'AC':
        q = v[v.arm == a].copy(); q['b'] = q.tm.dt.floor('6h'); w = 1 / q.v_obs_err ** 2; q['w'] = w; q['wv'] = w * q.v_obs; b = q.groupby('b').agg(w=('w', 'sum'), wv=('wv', 'sum'), n=('w', 'size')); b = b[b.n >= 6]; y = b.wv / b.w
        t = (b.index - pd.Timestamp('2026-07-01')).total_seconds() / 86400 + 1 + .125; s.append(dict(type='points', name=f'chamber {a}, 6 hours each', color=a, r=3, x=r(t, 5), y=r(y), e=r(b.w ** -.5, 2)))
        z = g[g.arm == a].iloc[::12]; s.append(dict(type='line', name=f'chamber {a}, smooth curve used', color=a, x=r((z.t - pd.Timestamp('2026-07-01')).dt.total_seconds() / 86400 + 1, 5), y=r(z.v))); print('v', a, g[g.arm == a].v.describe().round(2).to_dict())
    OUT['velocity'] = dict(type='plot', h=320, aria='drift velocity against date', table=False, x=dict(min=26.5, max=41.7, ticks=[27, 29, 31, 33, 35, 37, 39, 41], labels=['27 Jul', '29', '31', '2 Aug', '4', '6', '8', '10'], label='date in 2026'), y=dict(min=24, max=44, label='drift velocity in beam pulses [µm/ns]'), series=s)

def angle():
    m = pd.read_parquet(W + 'ntof_pass2/holistic8/refpoint/mcl.parquet'); ed = [0, .1, .2, .3, .4, .5]; rng = np.random.default_rng(1)
    for a in 'AC':
        s = []; q = m[m.arm == a]; d = pd.read_parquet(W + f'ntof_pass2/g4_sim/muons_{a}_pass2.parquet'); d = d[d.x_ok & d.x_quality_ok & (d.tan_u.abs() < .5) & (d.tan_v.abs() < .5)]; sg = np.sign(np.corrcoef(d.x_tan_theta, d.tan_u)[0, 1]); z = 1e3 * (sg * d.x_tan_theta - d.tan_u); k = z.abs() < 80
        for nm, col, op, t, x in (('muons in the data', a, False, q.tx.abs().to_numpy(), q.r.to_numpy()), ('simulated muons', 'ink3', True, d.tan_u.abs()[k].to_numpy(), z[k].to_numpy())):
            y, e, n = [], [], []
            for lo, hi in zip(ed[:-1], ed[1:]):
                c = x[(t >= lo) & (t < hi)]; y.append(r68(c)); e.append(np.std([r68(rng.choice(c, len(c))) for _ in range(200)])); n.append(len(c))
            print('angle', a, nm, 'all %.1f' % r68(x), list(zip(ed, np.round(y, 1), np.round(e, 1), n))); s.append(dict(type='points', name=nm, color=col, open=op, x=[.05, .15, .25, .35, .45], y=r(y), e=r(e, 2)))
        OUT['angle_' + a] = dict(type='plot', h=290, aria='angle error against angle', x=dict(min=0, max=.5, label='|tan θx| of the track'), y=dict(min=0, max=32, label='angle error, 68 % half width [mrad]'), series=s)
    st = {'A': [6.4, 5.7, 4.5, 2.4], 'C': [6.5, 5.15, 4.3, 4.0], 'D': [6.6, 5.55, 4.7, 3.1]}         # holistic8/refpoint/FINDINGS.txt, table VERDICTS (middle of the quoted ranges in step 2)
    OUT['pointing'] = dict(type='plot', h=310, aria='missing pointing width in steps', x=dict(min=.5, max=4.5, ticks=[1, 2, 3, 4], labels=['scattering', '+ muon error', '+ electron error', '+ even ring'], label='what is included in the simulation'), y=dict(min=0, max=8, label='width that is still missing, in quadrature [mm]'),
        series=[dict(type='points', name='chamber ' + a, color=a, dx=dx, x=[1, 2, 3, 4], y=st[a], e=[.25, .3, .25, .3]) for a, dx in zip('ACD', (-10, 0, 10))])

def b_cathode():
    v = pd.read_csv(R + '/rerun/ntof/holistic2/roles/bdrift/vtime.csv'); s = []
    for k, nm, c in (('< 0.1', 'leakage below 0.1 µA', 'ink3'), ('0.5-1.3', '0.5 to 1.3 µA', 'A'), ('1.3-2.5', '1.3 to 2.5 µA', 'D'), ('> 2.5', 'above 2.5 µA', 'C')):
        q = v[(v.leak == k) & (v.s < 1300) & (v.eV < 120)]; s.append(dict(type='points', name=nm, color=c, r=3.5, x=r(q.s / 60), y=r(q.V), e=r(q.eV, 2)))
    OUT['b_cathode'] = dict(type='plot', h=310, aria='cathode voltage of chamber B after a recharge', x=dict(min=0, max=20, label='time since the cathode was last recharged by a spark [min]'), y=dict(min=0, max=760, label='voltage of the drift cathode of chamber B [V]'), series=[dict(type='hline', y=700, dash=True, color='ink3', label='set value 700 V')] + s)
    print(pd.read_csv(R + '/rerun/ntof/holistic2/roles/bdrift/class_counts.csv'))

if __name__ == '__main__':
    if not os.path.exists(SC): count_chambers()
    for f in (early, nowall, noise, velocity, angle, b_cathode): f()
    json.dump(OUT, open(H + '/data/chambers.json', 'w'), ensure_ascii=False, separators=(',', ':')); print({k: len(json.dumps(v)) for k, v in OUT.items()})
