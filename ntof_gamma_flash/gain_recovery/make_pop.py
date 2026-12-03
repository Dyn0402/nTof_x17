"""make_pop.py -- build the normalised track population P0 (see common.py) -> $SAG/pop_norm.parquet.

Input: $SAG/tracks_gated.parquet (gated rows of tracks_sag.parquet, from build_table.py).
Output columns: arm, run, subrun, sidx (sub-run index), pt (1 dedicated, 0 parasitic), tms, tb (time bin 0..14),
lx (log10 q/q_ref, q_ref per chamber and sub-run and, for position splits, per band: lxy / lxx), yb, xb, e10, nx, ny,
ntof_run, bunch, event_id, tanx, tany, q (q_per_len).
    ../../.venv/bin/python make_pop.py
"""
import numpy as np, pandas as pd
import common as C

d = pd.read_parquet(f'{C.SAG}/tracks_gated.parquet')
d = d[d.arm.isin(C.ARMS) & d.q_per_len.notna() & (d.q_per_len < 1e5) & (d.q_per_len > 0) & d.t_since_flash_ns.notna() & d.e10.notna()]
d['tms'] = d.t_since_flash_ns / 1e6
d = d[(d.tms >= 1) & (d.tms < 76)]
par = (d.e10 > C.E10_PAR[0]) & (d.e10 < C.E10_PAR[1])
ded = d.e10 > C.E10_DED[0]
d = d[par | ded].copy()
d['pt'] = (d.e10 > 600).astype(np.int8)
d = d[~((d.arm == 'A') & d.run.isin(['run_79', 'run_81']))]
d['tb'] = np.clip(np.searchsorted(C.T_EDGES, d.tms, side='right') - 1, 0, 14).astype(np.int8)
d['yb'] = np.searchsorted(C.POS_EDGES, d.y_local.to_numpy(), side='right').astype(np.int8) - 1
d['xb'] = np.searchsorted(C.POS_EDGES, d.x_local.to_numpy(), side='right').astype(np.int8) - 1
d['sub'] = d.run + '_' + d.subrun
d['sidx'] = pd.factorize(d['sub'], sort=True)[0].astype(np.int16)
late = d[d.tms >= C.LATE[0]]
for name, keys in (('', ['arm', 'sub']), ('y', ['arm', 'sub', 'yb']), ('x', ['arm', 'sub', 'xb'])):
    ref = late.groupby(keys).q_per_len.median().rename('qref' + name)
    d = d.merge(ref.reset_index(), on=keys, how='left')
    d['lx' + name] = np.log10(d.q_per_len / d['qref' + name])
keep = ['arm', 'run', 'subrun', 'sidx', 'pt', 'tms', 'tb', 'lx', 'lxy', 'lxx', 'yb', 'xb', 'e10', 'x_n_strips', 'y_n_strips',
        'ntof_run', 'bunch', 'event_id', 'tanx', 'tany', 'q_per_len', 'qref', 'event_class', 'x_local', 'y_local',
        'path_len_mm', 'coinc_A', 'coinc_C', 'coinc_D']
d = d[keep].rename(columns={'q_per_len': 'q', 'x_n_strips': 'nx', 'y_n_strips': 'ny'})
d.to_parquet(f'{C.SAG}/pop_norm.parquet')
print(len(d)); print(d.groupby(['arm', 'pt']).size().unstack())
print(d.groupby('arm').qref.describe())
