"""export_second.py [share] -- data/second.json: second tracks in one chamber.  `share` first rebuilds the share against time from the track tables r5 (about 2 minutes, -> $WORK_DATA/ntof_pass2/holistic9/page5/share.csv)."""
import sys, os, json, glob, numpy as np, pandas as pd
H = os.path.dirname(os.path.abspath(__file__)); W = os.environ.get('WORK_DATA', '/media/ucla/work') + '/ntof_pass2/'; O = W + 'holistic9/page5/'
r4 = lambda x: [None if not np.isfinite(v) else float(f'{v:.4g}') for v in np.asarray(x, float)]
E = np.array([8, 10, 12, 14, 16, 18, 20, 22.5, 25, 30, 35, 40, 45, 50, 55, 60, 67, 74.]); KEEP = {'A': .83, 'C': .74}   # share of an unrelated track that is found beside another one (holistic2/roles/csecond)

def share():
    from sept26_prelim_analysis import pass1_tracks as p1; import pyarrow.dataset as ds
    f = ds.field('t_since_flash_ns').cast('float64'); t = p1.read_triggers(['run', 't_since_flash_ns'] + [f'trig_{a}' for a in 'ABCD'], filter=(f >= 8e6) & (f < 74e6)); t = t[t.run.str[4:].astype(int) >= 84]
    for a in 'ABCD': t['trig_' + a] = t['trig_' + a].fillna(False).astype(bool)
    q = t[(t.trig_B | t.trig_D) & ~t.trig_A & ~t.trig_C]; NS = np.histogram(q.t_since_flash_ns / 1e6, E)[0]; del t, q; rows = []; C = ['tag', 'event_id', 'arm', 'gated', 'angle_calibrated', 'point_like', 'corner_fake', 't_arr_ns', 't_since_flash_ns'] + [f'trig_{a}' for a in 'ABCD']; F = []
    for p in p1.files():
        n = os.path.basename(p).split('_'); 
        if int(n[2]) < 84: continue
        d = pd.read_parquet(p, columns=C); d = d[d.arm.isin(['A', 'C']) & d.gated.fillna(False).astype(bool) & d.angle_calibrated.fillna(False).astype(bool) & d.t_since_flash_ns.between(8e6, 74e6)]
        if len(d): F.append(d)
    d = pd.concat(F, ignore_index=True); d['ms'] = d.t_since_flash_ns / 1e6
    for a in 'ABCD': d['trig_' + a] = d['trig_' + a].fillna(False).astype(bool)
    d['pl'] = d.point_like.fillna(False).astype(bool)
    for a in 'AC':
        g = d[d.arm == a]; own = g[g['trig_' + a]].copy(); k = own.groupby(['tag', 'event_id'], sort=False).agg(ms=('ms', 'first'), n=('ms', 'size'), pl=('pl', 'any')); sl = g[(g.trig_B | g.trig_D) & ~g.trig_A & ~g.trig_C & ~g.pl]
        N = np.histogram(k.ms, E)[0]; n2 = np.histogram(k.ms[k.n >= 2], E)[0]; np2 = np.histogram(k.ms[(k.n == 2) & ~k.pl], E)[0]
        den = np.histogram(sl.ms[sl.t_arr_ns.between(240, 480)], E)[0]; hi = np.histogram(sl.ms[sl.t_arr_ns > 480], E)[0]; rnd = (den * 2.5 + hi) / NS; ernd = np.hypot(np.sqrt(den) * 2.5, np.sqrt(hi)) / NS
        for i in range(len(N)): rows.append(dict(arm=a, lo=E[i], hi=E[i + 1], N=N[i], n2=n2[i], share=100 * n2[i] / N[i], e=100 * n2[i]**.5 / N[i], clean=100 * np2[i] / N[i], unrel=100 * KEEP[a] * rnd[i], real=100 * (np2[i] / N[i] - KEEP[a] * rnd[i]), e_real=100 * np.hypot(np2[i]**.5 / N[i], np.hypot(KEEP[a] * ernd[i], .1 * KEEP[a] * rnd[i]))))
    T = pd.DataFrame(rows); T.to_csv(O + 'share.csv', index=False); print(T.round(3).to_string())

if 'share' in sys.argv: share()

T = pd.read_csv(O + 'share.csv'); P = {}; mid = lambda t: (t.lo + t.hi) / 2
X = lambda **k: dict(min=8, max=74, ticks=[10, 20, 30, 40, 50, 60, 70], label='time since the γ flash [ms]', **k)
P['share'] = dict(type='plot', h=330, aria='Share of tracked events with a second track in the same chamber, against time', x=X(), y=dict(min=0, max=2, ticks=[0, .5, 1, 1.5, 2], label='events with two or more tracks [%]'), series=[dict(type='points', name=f'chamber {a}', color=a, open=a == 'C', x=r4(mid(t)), y=r4(t.share), e=r4(t.e), xe=r4((t.hi - t.lo) / 2)) for a, t in T.groupby('arm')])
# parts: parts9.csv made by $WORK_DATA/ntof_pass2/holistic9/refdet9/a7.py (before 25 ms: fit of the time differences, unrelated tracks more frequent before the trigger; later: role close2)
C2 = W + 'holistic9/close2/'
for a, t in pd.read_csv(W + 'holistic9/refdet9/parts9.csv').groupby('arm'):
    P['parts_' + a] = dict(type='plot', h=300, aria=f'Real and unrelated second tracks in chamber {a}', x=X(), y=dict(min=0, max=1.1, ticks=[0, .25, .5, .75, 1], label='events with a second track [%]'), series=[dict(type='line', name='unrelated track', color='unrel', dash=True, x=r4(mid(t)), y=r4(t.unrel), table=True), dict(type='points', name='track of the same event', color=a, x=r4(mid(t)), y=r4(t.real), e=r4(t.e_real))])
# data over simulation, no rear sheet: holistic3/roles/second/nosheet_final.csv (25 mm capsule), sum from FINDINGS.txt
F = pd.read_csv(os.path.dirname(H) + '/holistic3/roles/second/nosheet_final.csv').query("build=='n12'").set_index('arm'); print(F.T.to_string())
P['ratio'] = dict(type='rows', aria='Second tracks, data divided by simulation', lab=170, ref=1, x=dict(min=.8, max=1.4, ticks=[.8, 1, 1.2, 1.4], label='second tracks after 25 ms, data / simulation'), rows=[dict(name='Chamber A', v=1.12, lo=1.04, hi=1.20, color='A', label='1.12 ± 0.08'), dict(name='Chamber C', v=1.06, lo=1.00, hi=1.12, color='C', label='1.06 ± 0.06'), dict(name='Both chambers', v=1.09, lo=1.02, hi=1.16, color='ink', label='1.09 ± 0.07')])
# distance: separation2.csv made by $WORK_DATA/ntof_pass2/holistic9/close2/sep2.py (X-ray points with their own shape and scale, 12B births at the turned beam, full errors)
S = pd.read_csv(C2 + 'separation2.csv'); S = S[(S.cut == .85) & (S.births == 'w1')]
for a, t in S.groupby('arm'):
    w = (t.hi - t.lo) / 10; ed = r4(np.r_[t.lo, t.hi.iloc[-1]])
    P['dist_' + a] = dict(type='plot', h=320, aria=f'Distance between the two tracks in chamber {a}', x=dict(min=0, max=400, ticks=[0, 100, 200, 300, 400], label='distance between the two tracks [mm]'), y=dict(min=0, max=26, ticks=[0, 5, 10, 15, 20, 25], label='per 100,000 events and 10 mm'), series=[dict(type='band', name='simulation', color='b12', edges=ed, lo=r4((t.exp - t.exp_err) / w), hi=r4((t.exp + t.exp_err) / w)), dict(type='points', name='data', color='ink', x=r4(mid(t)), xe=r4((t.hi - t.lo) / 2), y=r4(t.data / w), e=r4(t.data_err / w))])
# X-ray points
b = pd.read_parquet(W + 'holistic/close/blobs.parquet'); b = b[b['sample'] == 'beam']; ed = np.arange(1.5, 14.01, .5)
for a in 'AC':
    h = np.histogram(b[b.arm == a].E, ed)[0]; m = 1.18 * h.max(); print('points', a, h.sum(), (b.arm == a).sum())
    P['xray_' + a] = dict(type='plot', h=300, aria=f'Energy of the point-like deposits in chamber {a}', x=dict(min=1.5, max=14, ticks=[2, 4, 6, 8, 10, 12, 14], label='energy of the deposit [keV]'), y=dict(min=0, max=int(m) + 1, label='deposits per 0.5 keV'), series=[dict(type='steps', color=a, edges=r4(ed), y=h.tolist()), dict(type='vline', x=2.96, label='Ar'), dict(type='vline', x=6.4, label='Fe'), dict(type='vline', x=8.05, label='Cu', dy=16)])
B = pd.read_csv(W + 'holistic3/second/bench_own.csv'); lb = ['24–40', '40–80', '80–120', '120–400']
P['found'] = dict(type='plot', h=320, aria='Share of overlaid pairs found', x=dict(min=-.5, max=3.5, ticks=[0, 1, 2, 3], labels=lb, label='distance between the two tracks [mm]'), y=dict(min=0, max=1, ticks=[0, .25, .5, .75, 1], label='both tracks found, of all pairs'), series=[s for j, a in enumerate('AC') for t in [B[B.arm == a]] for s in (dict(type='points', name=f'chamber {a}, real tracks', color=a, x=[0, 1, 2, 3], dx=-9 + 14 * j, y=r4(t.real), e=r4(np.sqrt(t.real * (1 - t.real) / t.n_real))), dict(type='points', name=f'chamber {a}, simulated tracks', color=a, open=True, x=[0, 1, 2, 3], dx=-4 + 14 * j, y=r4(t.digi), e=r4(np.sqrt(t.digi * (1 - t.digi) / t.n_digi))))])
json.dump(P, open(H + '/data/second.json', 'w'), ensure_ascii=False, indent=0); print(list(P), os.path.getsize(H + '/data/second.json'))
