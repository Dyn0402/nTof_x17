#!/usr/bin/env python3
"""reduce_ev.py <in.root> <out stem> [--steps] -- skimmed 12B run (--ion 5:12 --skim) -> three tables; times are counted from the 12B decay.
 <stem>_events.parquet  one row per written event: event, vol (birth volume), src (caps, wall, plastic, liquid, lsvessel, chamber, other), birth_arm (0 D, 1 B, 2 A, 3 C, -1 capsule), x, y, z [mm], t_decay_ms, beta_ke (MeV, when the beta left a hit)
 <stem>_arms.parquet    per (event, arm) with any deposit: b0..b19 = the 20 wall bars, g0..g3 = wall groups (bars 1-16 by four), wall_max (largest bar), pL, pR, plas_max, liq [MeV, all but ions]; ion = MeV of alphas and C recoils; t_wall, t_plas, t_liq [ns] energy-weighted; ntrk
 <stem>_tracks.parquet  every e+- with >= 3 steps in a drift gap: event, arm, track, parent, particle, u, v, w (entry, chamber frame, mm), tu, tv (= du/dw, dv/dw), gx, gy, gz, px, py, pz, ke [MeV], t [ns], w_lo, w_hi, full (>= 20 mm), e_keV, n, ov, op (birth volume and process), ox, oy, oz, own_w, own_p [MeV: the track's own deposits in wall and plastic of this arm]
 <stem>_xray.parquet    photo- or Compton electrons made in the drift gas by a photon (>= 1 keV), one row per photon and arm: u, v, w, e_keV, n
 <stem>_steps.parquet   (--steps) all drift-gas steps of the triggered arms A and C, for the digitiser
"""
import sys, numpy as np, pandas as pd, uproot, pyarrow as pa, pyarrow.parquet as pq
inp, stem = sys.argv[1:3]; STEPS = '--steps' in sys.argv; s = lambda a: np.char.rstrip(a.astype(str), '\x00')
BR = ['eventID','trackID','parentID','armID','detType','particle','u','v','w','edep','ke','time','gx','gy','gz','px','py','pz','origin_vol','origin_proc','origin_ke','ox','oy','oz']
UH = np.array([[0,0,-1],[0,0,1],[1,0,0],[-1,0,0.]]); WH = np.array([[1,0,0],[-1,0,0],[0,0,1],[0,0,-1.]]); K = ['event','arm']
def src(v):
    if v.startswith('He3Cap'): return 'caps'
    if v == 'PlasticScint': return 'wall'
    if v in ('BackScintL','BackScintR'): return 'plastic'
    if v.startswith('BackScintTape'): return 'plastic_wrap'
    if v == 'LiqScint_1': return 'liquid'
    if v == 'LS_VesselCFRP': return 'lsvessel'
    if v == 'World': return 'air'
    return 'chamber'
def arm_of(x, z): return np.where(np.maximum(abs(x), abs(z)) < 200, -1, np.where(abs(x) > abs(z), np.where(x > 0, 0, 1), np.where(z > 0, 2, 3)))
f = uproot.open(inp); E = f['EventTree'].arrays(['eventID','vtx_x','vtx_y','vtx_z'], library='np'); E['capture_vol'] = np.array(['x'] * len(E['eventID'])); ev = pd.DataFrame(dict(event=E['eventID'], vol=s(E['capture_vol']), x=E['vtx_x'], y=E['vtx_y'], z=E['vtx_z']))
ev['src'] = ev.vol.map(src); ev['birth_arm'] = arm_of(ev.x.to_numpy(), ev.z.to_numpy()).astype('int8'); T = f['HitTree']; out = {k: [] for k in ('arms','tracks','xray','steps','t0')}
WR = None
def write_steps(y):                      # steps go to the file block by block, they are not kept in memory
    global WR; t = pa.Table.from_pandas(y, preserve_index=False).replace_schema_metadata(None)
    if WR is None: WR = pq.ParquetWriter(stem + '_steps.parquet', t.schema)
    WR.write_table(t)
def block(d):
    d = d.rename(columns=dict(eventID='event', armID='arm')); t0 = d.groupby('event').time.transform('min'); out['t0'].append(pd.DataFrame(dict(event=d.event, t0=t0)).drop_duplicates('event').merge(d[(d.origin_proc.str.startswith('Radioact')) & d.particle.isin(['e-'])].groupby('event').origin_ke.max().rename('beta_ke').reset_index(), on='event', how='left')); d['time'] -= t0; d = d[d.time < 1e6]
    ion = ~d.particle.isin(['e-','e+','gamma']); q = d[~ion & (d.detType != 'DriftGas') & (d.detType != 'AmpGas')].copy(); det = q.detType.to_numpy()
    q['ch'] = np.where(det == 'PlasticScint', np.clip(np.floor((q.u + 250) / 25), 0, 19), np.where(det == 'BackScintL', 20, np.where(det == 'BackScintR', 21, 22))).astype(int)
    a = q.groupby(K + ['ch']).edep.sum().unstack(fill_value=0.).reindex(columns=range(23), fill_value=0.) / 1e6; a.columns = [f'b{i}' for i in range(20)] + ['pL','pR','liq']; b = a.to_numpy()
    for i in range(4): a[f'g{i}'] = b[:, 1 + 4*i:5 + 4*i].sum(1)
    a['wall_max'] = b[:, :20].max(1); a['plas_max'] = b[:, 20:22].max(1); q['kind'] = np.where(q.ch < 20, 't_wall', np.where(q.ch < 22, 't_plas', 't_liq')); q['et'] = q.edep * q.time; m = q.groupby(K + ['kind'])[['et','edep']].sum(); a = a.join((m.et / m.edep).unstack().reindex(columns=['t_wall','t_plas','t_liq']))
    a = a.join((d[ion].groupby(K).edep.sum() / 1e6).rename('ion'), how='outer')
    g = d[(d.detType == 'DriftGas') & d.particle.isin(['e-','e+'])].sort_values(K + ['trackID','time'], kind='stable'); kt = K + ['trackID']; G = g.groupby(kt, sort=False)
    L = g.drop_duplicates(kt).drop(columns=['edep','detType']).set_index(kt).join(G.agg(w_lo=('w','min'), w_hi=('w','max'), e=('edep','sum'), n=('edep','size'))).reset_index()
    own = q.assign(o=np.where(q.ch < 20, 'own_w', np.where(q.ch < 22, 'own_p', 'own_l'))).groupby(kt + ['o']).edep.sum().unstack(fill_value=0.).reindex(columns=['own_w','own_p'], fill_value=0.) / 1e6; x = L[L.origin_vol.str.startswith('DriftGas') & L.origin_proc.isin(['phot','compt'])]
    x = x.groupby(K + ['parentID']).agg(u=('u','first'), v=('v','first'), w=('w','first'), e_keV=('e', lambda t: t.sum() / 1e3), n=('n','sum'), t=('time','first'), op=('origin_proc','first')).reset_index(); x = x[x.e_keV >= 1.]; out['xray'].append(x)
    L = L[L.n >= 3].join(own, on=kt); L[['own_w','own_p']] = L[['own_w','own_p']].fillna(0.); p = L[['px','py','pz']].to_numpy(); A = L.arm.to_numpy(); pw = (p * WH[A]).sum(1); pw = np.where(abs(pw) < 1e-6, 1e-6, pw); L['tu'] = (p * UH[A]).sum(1) / pw; L['tv'] = p[:, 1] / pw; L['full'] = (L.w_hi - L.w_lo) >= 20; L['e_keV'] = L.e / 1e3
    L = L[L.full | (L.e_keV > 3)]; out['tracks'].append(L.drop(columns='e').rename(columns=dict(trackID='track', parentID='parent', time='t', origin_vol='ov', origin_proc='op')).drop(columns='origin_ke')); a = a.join(L[L.full].groupby(K).size().rename('ntrk'), how='left'); a['ntrk'] = a.ntrk.fillna(0).astype('int16'); out['arms'].append(a.fillna({'ion': 0.}).reset_index())
    if STEPS:
        c = a[(a.wall_max >= .2) & (a.plas_max >= 1.5)].reset_index()[K]; c = c[c.arm >= 2]; y = d[d.detType == 'DriftGas'].merge(c, on=K)[K + ['trackID','u','v','w','edep','ke','time']]; write_steps(y.astype({k: np.float32 for k in ('u','v','w','edep','ke','time')}).astype({k: np.int32 for k in ('event','arm','trackID')}))
n = T.num_entries; ids = T['eventID'].array(library='np'); assert (np.diff(ids) >= 0).all(); cut = 0; B = int(next((x[8:] for x in sys.argv if x.startswith('--block=')), 400_000))      # entries per block; 1.5e6 needed 3.2 GB for 1e6 decays
while cut < n:
    e = min(cut + B, n)
    if e < n: e = int(np.searchsorted(ids, ids[e], 'left')); e = e if e > cut else int(np.searchsorted(ids, ids[cut], 'right'))
    t = T.arrays(BR, entry_start=cut, entry_stop=e, library='np'); block(pd.DataFrame({k: (s(v) if v.dtype == object else v) for k, v in t.items()})); cut = e
if WR is not None: WR.close()
t0 = pd.concat(out.pop('t0')); ev = ev.merge(t0, on='event', how='left'); ev['t_decay_ms'] = ev.pop('t0') / 1e6; ev.to_parquet(stem + '_events.parquet', index=False)
for k, v in out.items():
    if k == 'steps': continue
    d = pd.concat(v, ignore_index=True); fl = [c for c in d.columns if d[c].dtype == np.float64]; d[fl] = d[fl].astype(np.float32); d.to_parquet(f'{stem}_{k}.parquet', index=False); print(k, len(d))
a = pd.concat(out['arms']); trg = a[(a.wall_max >= .285) & (a.plas_max >= 3.2)]; print('events', len(ev), 'triggered arms', len(trg), 'with a full track', int((trg.ntrk > 0).sum()))
