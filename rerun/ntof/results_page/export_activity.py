"""export_activity.py [fit] -- charts of the section "Other activities" -> data/activity.json
"fit" redoes the fits of the windows without protons (1 minute) -> $WORK_DATA/ntof_pass2/holistic9/page4/act2.json; without it the stored fits are used.
Windows: holistic9/refsoft/w.npz (own reduction of role refsoft) and log.npz (complete list of beam pulses from the accelerator log). Model: 8Li 0.839 s, short part 8.8 s, 28Al 2.245 min, 18 min, 56Mn 2.58 h, one constant per run.
Geant4 28Al: holistic8/al28/g_nph.parquet (scaled there by 0.96 for the exit window and 0.86 for the fibre; the flux factor is in its weights), then scaled to ROOM1231 with G28 (holistic10/refroom10). Pauses: runs 224608-613 and 224678-687, same windows and pulse list. 8Li: holistic8/li8 and refli8, typed.
Short activity, height and models, and 28Al by place: holistic9/refshort/fig1_refshort.json (the referee, with the right thickness of fibre).
Run with X17_W_STRIP=35.1 PYTHONPATH=<repo>, WORK_DATA set."""
import json, os, sys
import numpy as np, pandas as pd
sys.dont_write_bytecode = True
H = os.path.dirname(os.path.abspath(__file__)); N = os.environ.get('WORK_DATA', '/media/ucla/work') + '/ntof_pass2/'; ME = N + 'holistic9/page4/'; RS = N + 'holistic9/refsoft/'
r = lambda a, k=4: [None if not np.isfinite(v) else float(f'{v:.{k}g}') for v in np.asarray(a, float).ravel()]; ll = np.log(2)
HLF = [.839, 8.8, 2.245 * 60, 18 * 60., 2.579 * 3600]; E_B = np.r_[np.arange(.6, 2.61, .2), 3, 4]; E_W = np.r_[np.arange(.2, 2.01, .2), 2.5, 3]
if 'fit' in sys.argv:
    os.chdir(ME); sys.path.insert(0, ME)              # lib.py, w.npz, log.npz copied from refsoft
    from lib import *
    s = OK; o = {}; print('charge in the DAQ pulse lists / accelerator log %.3f' % (LQ[LM].sum() / LQ[LT > LT[LM][0]].sum())); c = np.r_[0, np.cumsum(LQ)]; tm = np.median(t); cm = np.r_[0, np.cumsum(LQ * (LT - tm))]; F = lambda C, x: C[np.searchsorted(LT, x)]
    lag = np.array([.9, 1.8, 3, 4.2, 6, 10., 16, 25, 45, 90, 180, 330, 600, 1000, 1800]); XX = np.stack([F(c, t - a) - F(c, t - b) for a, b in zip(lag[:-1], lag[1:])], 1)
    ml = [float((((t - tm) * XX[:, i])[s] - (F(cm, t - a) - F(cm, t - b))[s]).sum() / XX[s, i].sum()) for i, (a, b) in enumerate(zip(lag[:-1], lag[1:]))]     # proton-weighted mean age
    XM = np.stack([idx(h) for h in HLF], 1); IDX = {}
    def older(T12, L=1800.):                           # activity of the pulses more than L seconds ago
        ta = T12 / ll; j = np.searchsorted(LT, t - L) - 1; v = 0.; S = np.empty(len(LT))
        for i, (d, q) in enumerate(zip(np.exp(-np.diff(LT, prepend=LT[0]) / ta).tolist(), LQ.tolist())): v = v * d + q; S[i] = v
        return np.where(j >= 0, S[np.maximum(j, 0)] * np.exp(-np.clip((t - LT[np.maximum(j, 0)]) / ta, 0, 700)), 0.) / ta * LIVE
    Z = np.stack([older(HLF[3]), older(HLF[4])], 1); o.update(lag=lag.tolist(), ml=ml, windows=int(s.sum()), windows_beam=int((s & (last < 40)).sum()))
    for nm, y in (('wall', Yw(.3, 2)), ('wall_g4', Yw(.5, 1.2)), ('bar', Yb(1, 3))):
        k = len(lag) - 1; b, e, _, _ = fit(y[s], np.c_[XX * LIVE, Z][s], run[s]); p, pe, dev, _ = fit(y[s], XM[s], run[s]); o[nm] = dict(rate=b[:k].tolist(), err=e[:k].tolist(), par=p[:5].tolist(), epar=pe[:5].tolist(), dev=float(dev)); print(nm, p[:5].round(0), pe[:5].round(0))
        q, qe, _, _ = fit(y[s], XM[s], None); print('   one constant', q[:5].round(0), qe[:5].round(0))
    for nm, ed, Y in (('sbar', E_B, Yb), ('swall', E_W, Yw)): R = [fit(Y(a, b)[s], XM[s], run[s]) for a, b in zip(ed[:-1], ed[1:])]; o[nm] = dict(y=[x[0][:5].tolist() for x in R], e=[x[1][:5].tolist() for x in R])
    def scan(y, ts, oth):
        D_ = np.array([fit(y[s], np.stack([idx(h) for h in oth + [z]], 1)[s], run[s], 8)[2] for z in ts]); k = int(np.clip(D_.argmin(), 1, len(ts) - 2)); a = np.polyfit(np.log(ts[k-1:k+2]), D_[k-1:k+2], 2); return float(np.exp(-a[1] / 2 / a[0])), float(np.exp(a[0]**-.5)), (D_ - D_.min()).round(1).tolist()
    o['t_al'] = scan(Yb(1, 3), np.array([1.75, 2, 2.245, 2.5, 2.8]) * 60, [HLF[0], HLF[1], HLF[3], HLF[4]]); o['t_short'] = scan(Yw(.3, 2), np.array([5, 6, 7.13, 8.4, 9.5, 11, 13.]), [HLF[0], HLF[2], HLF[3], HLF[4]]); print(o['t_al'], o['t_short']); json.dump(o, open(ME + 'act2.json', 'w'))
o = json.load(open(ME + 'act2.json')); D = {}
def curve(par, x): return sum(p * np.exp(-x / (h / ll)) / (h / ll) for p, h in zip(par, HLF))
x = np.geomspace(1.2, 1800, 90)
def decay(nm, lab, ymin, ymax, parts):
    q = o[nm]; y, e = np.array(q['rate']), np.array(q['err']); k = y > ymin; k &= y > e
    return dict(type='plot', h=400, aria=lab, x=dict(min=1, max=2000, log=True, ticks=[1, 10, 100, 1000], labels=['1 s', '10 s', '100 s', '1000 s'], label='time after the beam pulse'), y=dict(min=ymin, max=ymax, log=True, label='pulses per second after one nominal pulse'),
        series=[dict(type='points', name='data', color='ink', x=r(np.array(o['ml'])[k]), y=r(y[k]), e=r(e[k], 2)), dict(type='line', name='sum of the fit', color='ink3', x=r(x), y=r(curve(q['par'], x)))] + [dict(type='line', name=n, color=c, x=r(x), y=r(q['par'][i] * np.exp(-x / (HLF[i] / ll)) / (HLF[i] / ll))) for i, n, c in parts])
D['walls'] = decay('wall', 'Wall pulses after one beam pulse', .03, 100, [(0, '⁸Li, 0.84 s', 'b12'), (1, 'short activity, 8.8 s', 'cap'), (2, '²⁸Al, 2.2 min', 'C')])
D['plastics'] = decay('bar', 'Plastic pulses after one beam pulse', .005, 30, [(2, '²⁸Al, 2.2 min', 'C')])
G = pd.read_parquet(N + 'holistic8/al28/g_nph.parquet'); G = G[G.A == 28].copy(); G28 = dict(bar=457 / 505, wall=602 / 598); G['w'] = G.w * G.det.map(G28).astype(float); g4 = {}
for nm, det, ed, top in (('al_bar', 'bar', E_B, 900), ('al_wall', 'wall', E_W, 1500)):
    s = o['s' + ('bar' if det == 'bar' else 'wall')]; d = np.diff(ed); q = G[G.det == det]; h = np.histogram(q.E, ed, weights=q.w)[0] / d
    D[nm] = dict(type='plot', h=330, aria='Energy of the 28Al part', x=dict(min=0, max=3 if det == 'bar' else 2.5, label='energy [MeV]'), y=dict(min=0, max=top, label='pulses per MeV and nominal pulse'), series=[dict(type='steps', name='Geant4, ²⁸Al decays', color='C', edges=r(ed), y=r(h)), dict(type='points', name='data, the part that lives 2.2 min', color='ink', x=r((ed[1:] + ed[:-1]) / 2), xe=r(d / 2), y=r(np.array(s['y'])[:, 2] / d), e=r(np.array(s['e'])[:, 2] / d, 2))])
for det, a, b, nm in (('bar', 1, 3, 'bar'), ('wall', .5, 1.2, 'wall_g4')): q = G[(G.det == det) & G.E.between(a, b)].w.sum(); print('28Al', det, a, b, 'data %.0f +- %.0f, Geant4 %.0f, ratio %.2f +- %.2f (counting)' % (o[nm]['par'][2], o[nm]['epar'][2], q, o[nm]['par'][2] / q, o[nm]['epar'][2] / q))
# short part: spectra
s = o['swall']; d = np.diff(E_W); D['short'] = dict(type='plot', h=330, aria='Energy of the short activity in the walls', x=dict(min=0, max=3, label='energy in the walls [MeV]'), y=dict(min=-60, max=450, label='pulses per MeV and nominal pulse'), series=[dict(type='hline', y=0), dict(type='points', name='part that lives 8.8 s', color='cap', x=r((E_W[1:] + E_W[:-1]) / 2), xe=r(d / 2), y=r(np.array(s['y'])[:, 1] / d), e=r(np.array(s['e'])[:, 1] / d, 2))])
S9 = json.load(open(N + 'holistic9/refshort/fig1_refshort.json')); eY, eW9 = np.array(S9['eY']), np.array(S9['eW']); dy = np.diff(eY) / 10; n9 = sum(S9['short_height'])
D['short']['series'][1:1] = [dict(type='steps', name=n, color=c, edges=r(eW9[:-1]), y=r(np.array(S9['walls'][k])[:-1] / np.diff(eW9)[:-1])) for k, n, c in (('INCL', 'made in the capsule, INCL model', 'C'), ('Binary, isomer share .47', 'the same, Binary model', 'ink3'))]
D['height'] = dict(type='plot', h=330, aria='Height of the short activity in the walls', x=dict(min=-400, max=400, label='height along the wall [mm], 0 is the middle'), y=dict(min=0, max=8, label='pulses per 10 mm and nominal pulse'), series=[dict(type='steps', name=n, color=c, edges=r(eY), y=r(np.array(S9['height'][k]) / sum(S9['height'][k]) * n9 / dy)) for k, n, c in (('bp_cap', 'made in the capsule', 'C'), ('g613', 'photons from below, 6.1 MeV', 'limit'))] + [dict(type='points', name='short activity, data', color='ink', x=r((eY[1:] + eY[:-1]) / 2), xe=r(np.diff(eY) / 2), y=r(np.array(S9['short_height']) / dy), e=r(np.array(S9['short_height_err']) / dy, 2))])
# 8Li: per lag (holistic8/li8/FINDINGS.txt, table "per lag"), amplitude 10.0 +- 1.5 Hz (holistic8/refli8/FINDINGS.txt)
xx = np.linspace(0, 5, 60); f8 = np.exp(-xx / 1.21); D['li8'] = dict(type='plot', h=330, aria='8Li triggers after earlier pulses', x=dict(min=0, max=5, label='time after the beam pulse [s]'), y=dict(min=0, max=12, label='triggers per second after one nominal pulse'), series=[dict(type='band', x=r(xx), lo=r(8.5 * f8), hi=r(11.5 * f8), name='mean life of ⁸Li, 1.21 s, 10.0 ± 1.5 per second at time zero', color='b12'), dict(type='points', name='measured, pulses 1.2, 2.4 and 3.6 s earlier', color='ink', x=[1.2, 2.4, 3.6], y=[4.3, 2.2, 1.3], e=[.7, .9, .6])])
R = lambda n, v, e, c, lab=None: dict(name=n, v=v, lo=round(max(v - e, 0), 4), hi=round(v + e, 4), label=lab or f'{v:.2f} ± {e:.2f}', color=c)
D['li8models'] = dict(type='rows', lab=270, aria='8Li per 12B, measurement and models', x=dict(min=0, max=.32, label='⁸Li decays per ¹²B decay, ³He capsule'), rows=[R('Chamber tracks', .162, .030, 'b12'), R('Triggers after earlier pulses', .196, .033, 'b12'), R('Adopted', .18, .03, 'ink'), R('ENDF/B-VIII.0', .137, .019, 'sim' if 0 else 'ink3'), R('Geant4 Binary', .129, .018, 'ink3'), R('Geant4 INCL', .230, .032, 'ink3'), R('Geant4 Bertini', .0056, .001, 'ink3', '0.006')])
# slow activity: two pauses, all beam pulses of the accelerator log, one amount per proton for both pauses, one constant per pause; two choices for the part of 10 to 20 min
if 'fit' in sys.argv:
    PJ = (run >= 224608) & (run <= 224613); PA = (run >= 224678) & (run <= 224687); s = (PJ | PA) & (t > 1e6) & (nb < 100) & (last > 60); y = Yw(.3, 2)[s]; o['pause'] = {}; tl = last[s] / 3600; aug = PA[s]
    FT = [('²⁷Mg (9.5 min) and a part of 115 min', 9.458 * 60, 115 * 60.), ('¹¹C (20 min) and ⁵⁶Mn (155 min)', 20.36 * 60, HLF[4])]; MU = {}
    for n, m_, sl in FT: p, pe, dev, mu = fit(y, np.stack([idx(HLF[2]), idx(m_), idx(sl)], 1)[s], aug.astype(int)); MU[n] = mu; print('pauses', n, p.round(0), pe.round(0), 'deviance', round(dev, 1))
    for k, q in (('jul', ~aug), ('aug', aug)):
        ed = np.arange(0, 11, .25 if k == 'jul' else .33); i = np.digitize(tl[q], ed); u = [j for j in np.unique(i) if (i == j).sum() > 200]; g = lambda v: [float(v[q][i == j].mean() / LIVE) for j in u]
        o['pause'][k] = dict(x=[float(tl[q][i == j].mean()) for j in u], y=g(y), e=[float(np.sqrt(y[q][i == j].sum()) / (i == j).sum() / LIVE) for j in u], fit={n: g(v) for n, v in MU.items()}); print(k, 'first window %.2f h after the last pulse' % tl[q].min(), {n: round(float((((np.array(o['pause'][k]['y']) - np.array(f)) / np.array(o['pause'][k]['e']))**2).sum()), 1) for n, f in o['pause'][k]['fit'].items()}, len(u))
    json.dump(o, open(ME + 'act2.json', 'w'))
for k in ('jul', 'aug'):
    q = o['pause'][k]; lo, hi = (min(q['y']), max(q['y'])); D['pause_' + k] = dict(type='plot', h=330, aria='Wall rate in the beam pause', x=dict(min=0, max=6 if k == 'jul' else 10, label='hours after the last beam pulse'), y=dict(min=225, max=310, label='wall pulses per second'), series=[dict(type='points', name='data', color='ink', x=r(q['x']), y=r(q['y']), e=r(q['e'], 2))] + [dict(type='line', name=n, color=c, dash=d_, x=r(q['x']), y=r(f)) for (n, f), c, d_ in zip(q['fit'].items(), ('C', 'cap'), (False, True))])
json.dump(D, open(H + '/data/activity.json', 'w'), separators=(',', ':'), ensure_ascii=False); print(list(D), os.path.getsize(H + '/data/activity.json'))
