"""cuts.py -- the selection of compact (point-like) deposits next to a bench muon.  One function for everybody: select(row) or, on an own cluster table, pairs(d).

Input: select/clusters2_<row>.parquet (find2.py: every connected region of every view, from the full waveforms, touching deposits split).
  clean(d)   events without discharge or noise band: < NSTR strips above 6 sigma in either view
  pairs(d)   x-y pairs of regions: equal charge, onset and time profile (cos); one to one, least total cost (Hungarian) over the event
  muon       the largest region with a long X duration (rt_x > RT_MU) that has a long Y region in the same event, paired in charge or not
  point      X duration of one electronics pulse (RT_LO < rt_x < RT_PT), y no longer than a point with its RC tail, not at the ends of the board
Charge is in units of the median muon charge at the same place (40 mm cells) and in the same file: E.  All numbers below were chosen on Run 1 (A1).
"""
import os, numpy as np, pandas as pd
from scipy.optimize import linear_sum_assignment
W = os.path.join(os.environ.get('WORK_DATA', '/media/ucla/work'), 'nTof_x17/bench_xray')
NSTR, QMIN = 90, 2500.             # strips over 6 sigma per view; charge per view [ADC x sample]
DS = 2                             # |onset x - y - median| [samples]
COS = 0.95                         # likeness of the X and Y time profiles (true muon pairs: 1 % below 0.95)
AS = 0.10                          # |charge asymmetry - median of the muons|, 1.5 x wider if a sample is saturated
RT_LO, RT_PT, RT_MU = 1.7, 2.6, 3.2 # rms duration of the X charge [samples]: pulse alone 2.0-2.4, a muon 3.8-5
RTY, RSX, RSY = 7.0, 1.4, 1.8      # upper limits for a point: rms duration in Y, rms strips in X and in Y (points by eye <= 1.26, 1.63; curling electrons mostly above)
XF, YF = (8, 503), (32, 474)       # strips used: muons that clip the y sides (strips 24-30 and 480-487) leave short, point-like pieces there
NREG = 4                           # at most so many regions > QMIN per view (long, nearly horizontal tracks break into many)
CELL = 40.                         # mm


def clean(d):
    n = d.groupby('event_id').nstr.max(); return d[d.event_id.map(n) < NSTR]


def _cand(d, swap=None):
    """All x-y combinations of clean events. swap: event_id map applied to the y view (null)."""
    g = clean(d); g = g[g.q > QMIN]; x = g[g.view == 'x'].drop(columns='view'); y = g[g.view == 'y'].drop(columns=['view', 'ts', 'ftst', 'file', 'nstr'])
    if swap is not None: y = y.assign(event_id=y.event_id.map(swap)).dropna(subset='event_id')
    n = g.groupby(['event_id', 'view']).size().groupby('event_id').max(); x = x.assign(nreg=x.event_id.map(n))
    p = x.merge(y, on='event_id', suffixes=('_x', '_y')); p['ds'] = p.t0_x - p.t0_y; p['dp'] = p.tpk_x - p.tpk_y; p['anys'] = (p.split_x + p.split_y) > 0
    p['asym'] = np.where(p.anys, (p.qr_x - p.qr_y) / (p.qr_x + p.qr_y), (p.q_x - p.q_y) / (p.q_x + p.q_y)); p['Q'] = p.qr_x + p.qr_y       # box charge, or region charge if a neighbour was split off
    A, B = (np.clip(np.stack(p[k]), 0, None) for k in ('prof_x', 'prof_y')); p['cos'] = (A * B).sum(1) / np.sqrt((A ** 2).sum(1) * (B ** 2).sum(1) + 1e-9); return p


def refs(d):
    """Medians of the single muons of the row: onset and peak difference, asymmetry, charge."""
    p = _cand(d); n = p.groupby('event_id').Q.transform('size'); m = p[(n == 1) & (p.rt_x > RT_MU) & (p.t1_x - p.t0_x > 14)]; f = m.groupby('file').Q.median()
    m = m.assign(n=m.Q / m.file.map(f), ix=np.floor(m.pos_x / CELL), iy=np.floor(m.pos_y / CELL)); g = m.groupby(['ix', 'iy']).n.agg(['median', 'size']); g = g[g['size'] >= 12]['median']
    return dict(ds=m.ds.median(), dp=m.dp.median(), asym=m.asym.median(), asym_split=((m.qr_x - m.qr_y) / (m.qr_x + m.qr_y)).median(), Q=m.Q.median(), file=f, cell=g, n_single=len(m))


def pairs(d, r=None, swap=None, asym=AS):
    r = r or refs(d); p = _cand(d, swap); p['da'] = p.asym - np.where(p.anys, r['asym_split'], r['asym']); p['ds'] -= r['ds']; p['dp'] -= r['dp']
    p = p[(p.ds.abs() <= DS) & (p.da.abs() < np.where(p.sat_x | p.sat_y, 1.5, 1.) * asym) & (p.cos > COS)].reset_index(drop=True); p['cost'] = (p.da / .04) ** 2 + ((1 - p.cos) / .012) ** 2 + p.ds ** 2
    n = p.groupby('event_id').cost.transform('size'); keep = p.index[n == 1].tolist()
    for _, g in p[n > 1].groupby('event_id'):
        m = g.pivot_table(index='strip_x', columns='strip_y', values='cost'); a, b = linear_sum_assignment(m.fillna(1e3).to_numpy()); ij = set(zip(m.index[a], m.columns[b])); keep += [i for i, k in zip(g.index, zip(g.strip_x, g.strip_y)) if k in ij]
    p = p.loc[sorted(keep)]; c = pd.MultiIndex.from_arrays([np.floor(p.pos_x / CELL), np.floor(p.pos_y / CELL)]).map(r['cell']).to_numpy(float)
    p['E'] = p.Q / p.file.map(r['file']).to_numpy(float) / np.where(np.isfinite(c), c, 1.)
    p['fid'] = p.strip_x.between(*XF) & p.strip_y.between(*YF); p['sat'] = p.sat_x | p.sat_y; p['rtp'] = p.rtu_x.fillna(p.rt_x)
    p['point'] = p.rtp.between(RT_LO, RT_PT) & (p.rt_y < RTY) & (p.rs_x < RSX) & (p.rs_y < RSY) & (p.nreg <= NREG) & p.fid
    m = p[p.rt_x > RT_MU].sort_values('Q', ascending=False).drop_duplicates('event_id'); p['is_mu'] = p.index.isin(m.index); p.loc[p.is_mu, 'point'] = False; m = m.set_index('event_id')
    if swap is None:                                       # muons whose two views do not balance (a second deposit under one view): largest long region of each view
        g = clean(d); g = g[(g.q > QMIN) & (g.rt > RT_MU) & ~g.event_id.isin(m.index)].sort_values('q', ascending=False).drop_duplicates(['event_id', 'view']); u, v = (g[g.view == k].set_index('event_id') for k in 'xy'); u = u.join(v, how='inner', lsuffix='_x', rsuffix='_y'); u['Q'] = u.qr_x + u.qr_y; r['mu_all'] = set(m.index) | set(u.index); m = pd.concat([m, u[[k for k in u if k in m]]])
    p['mu'] = p.event_id.isin(m.index)
    # touching in both views: an end piece of an inclined track looks like a point too.  The rest of the split region must begin before the point and end after it (X view)
    s = p.point & (p.split_x == 1) & (p.split_y == 1); g = d[(d.view == 'x') & (d.split == 1) & d.event_id.isin(p.event_id[s])] if swap is None else d[:0]
    if len(g):
        m2 = p.loc[s, ['event_id', 'strip_x', 't0_x', 't1_x']].reset_index().merge(g[['event_id', 'strip', 't0', 't1']], on='event_id'); m2 = m2[(m2.strip - m2.strip_x).abs() > .01]; m2['ok'] = (m2.t0 <= m2.t0_x + 1) & (m2.t1 >= m2.t1_x - 1) & ((m2.strip - m2.strip_x).abs() < 25)
        ok = m2.groupby('index').ok.any(); p.loc[s, 'point'] = p.index[s].map(ok).fillna(False).to_numpy(bool)
    for k in ('pos_x', 'pos_y', 't0_x', 'Q', 'rt_x', 'strip_x', 'strip_y'): p['mu_' + k] = p.event_id.map(m[k])
    p['dx'] = p.pos_x - p.mu_pos_x; p['dy'] = p.pos_y - p.mu_pos_y; p['r'] = np.hypot(p.dx, p.dy); return p


def load(row): return pd.read_parquet(f'{W}/select/clusters2_{row}.parquet')


def select(row):
    d = load(row); r = refs(d); p = pairs(d, r); return p[p.point].copy(), p, r
