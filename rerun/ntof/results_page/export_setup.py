"""export_setup.py -- tables behind the section "Set-up and data" -> data/setup.json. Prints the totals used in results/setup.json.
Reads the campaign tables of the site repo (dylan-cern-site/data), the PS pulse monitor (beam_july/slow_control/beam_intensity), and the pass 2 tables of this repo."""
import collections, csv, datetime as dt, glob, json, os
import numpy as np, pandas as pd
H = os.path.dirname(os.path.abspath(__file__)); R = os.path.abspath(H + '/../../..'); S = os.path.expanduser('~/PycharmProjects/dylan-cern-site/data/')
BI = '/media/dylan/data/x17/beam_july/slow_control/beam_intensity/beam_intensity_2026-*.csv'
r = lambda x, k=4: [None if not np.isfinite(v) else float(f'{v:.{k}g}') for v in np.asarray(x, float)]
D0 = dt.datetime(2026, 7, 1).timestamp(); day = lambda t: (np.asarray(t, float) - D0) / 86400 + 1          # local (CERN) time: 1.0 = 1 July 0 h, 32.0 = 1 August
at = lambda *a: float(day(dt.datetime(2026, *a).timestamp()))
TX = [1, 5, 10, 15, 20, 25, 30, 35, 40]; TL = ['1 Jul', '5', '10', '15', '20', '25', '30', '4 Aug', '9']; X = dict(min=1, max=42, ticks=TX, labels=TL, label='date in 2026')
OUT = {}
# 1. protons on target while DREAM was taking data
T, I = [], []
for f in sorted(glob.glob(BI)):
    for q in csv.DictReader(open(f)):
        try: a, b = float(q['unix_ts']), float(q['intensity_e10'])
        except (ValueError, TypeError, KeyError): continue
        if b > 100: T.append(a); I.append(b * 1e10)
T, I = np.array(T), np.array(I); o = np.argsort(T); T, I = T[o], I[o]
RUN = json.load(open(S + 'x17-runs.json'))['runs']; NAME = {'none': 'no target', 'Marex': 'MArEx', 'B4C': 'B₄C disc', '3He': '³He capsule'}; COL = {'none': 'ink3', 'Marex': 'D', 'B4C': 'C', '3He': 'A'}
use = np.full(len(T), '', object); tot = collections.defaultdict(lambda: np.zeros(4)); prod = np.zeros(4)
for u in RUN:
    if u['mode'] != 'beam': continue
    g = 'B4C' if u['n'] in (38, 39, 40) else u['tgt']          # run 38 is logged as MArEx, the disc was already in (ntof_gamma_flash/charge_configs)
    for s in u['sr']:
        if not (s[1] and s[2]): continue
        a, b = np.searchsorted(T, [s[1], s[1] + s[2]]); use[a:b] = g; v = np.array([1, s[2] / 3600, b - a, s[3] or 0]); tot[g] += v
        if u['n'] >= 79: prod += v
ser, c = [], 0.
for g in ('none', 'Marex', 'B4C', '3He'):
    k = use == g; P = I[k].sum(); print(NAME[g], 'sub-runs %d  hours %.1f  pulses %d  triggers %.0f' % tuple(tot[g]), 'protons %.4g' % P)
    ed = np.arange(np.floor(day(T[k][0])), np.ceil(day(T[k][-1])) + .01, .25); cu = np.array([I[k][day(T[k]) <= e].sum() for e in ed]); ser.append(dict(type='line', name=NAME[g], color=COL[g], width=2.6, x=r(ed, 5), y=r(cu / 1e18), table=True))
print('production (run 79 on) protons %.4g' % sum(I[np.searchsorted(T, s[1]):np.searchsorted(T, s[1] + s[2])].sum() for u in RUN if u['mode'] == 'beam' and u['n'] >= 79 for s in u['sr'] if s[1] and s[2]), prod)
ev = [(at(7, 15, 12, 12), 'capsule in', 12), (at(7, 23, 13), 'noise ×2', 28), (at(7, 26, 18, 7), 'production', 44), (at(8, 4, 8, 45), 'shield off', 12), (at(8, 10, 10), 'end', 12)]
OUT['protons'] = dict(type='plot', h=340, aria='protons on target against date for each target', x=X, y=dict(min=0, max=3.3, label='protons on target during data taking [10¹⁸]'), series=ser + [dict(type='vline', x=round(t, 3), label=l, dy=d) for t, l, d in ev])
# 2. joining of the two DAQs
m = json.load(open(S + 'x17-match.json')); h = np.array(m['hist']['counts'], float); ed = np.arange(-25, 26); print('residual: n', h.sum(), 'mean', (h * (ed[:-1] + .5)).sum() / h.sum())
cu = np.r_[0, np.cumsum(h)] / h.sum(); print('16/50/84 %', np.interp([.16, .5, .84], cu, ed))
OUT['match_dt'] = dict(type='plot', h=270, aria='time residual', x=dict(min=-25, max=25, unit='ns', label='trigger time in DREAM minus coincidence time in n_TOF [ns]'), y=dict(min=0, max=7.6, label='share of matched triggers per ns [%]'), series=[dict(type='steps', name='matched triggers', color='A', edges=ed.tolist(), y=r(100 * h / h.sum()))])
F = m['pulses']; print({k: F[k] for k in F if k not in ('states', 'frac_hist') and len(str(F[k])) < 400}); f = np.array(F['frac_hist']['all'], float) if isinstance(F['frac_hist'], dict) else np.array(F['frac_hist'], float); f = f / f.sum()
print('match fraction hist sum', f.sum(), 'below 0.9:', f[:90].sum()); f2 = np.r_[f[:99], f[99:].sum()]
OUT['match_frac'] = dict(type='plot', h=270, aria='matched fraction per pulse', x=dict(min=70, max=100, unit='%', label="matched share of a pulse's triggers [%]"), y=dict(min=0, max=None, label='share of beam pulses per 1 % [%]'), series=[dict(type='bars', name='beam pulses', color='good', edges=list(range(70, 101)), y=r(100 * f2[70:]))])
OUT['match_frac']['y']['max'] = float(np.ceil(100 * f2.max() * 1.1))
# 3. from when the chambers can be used
E = pd.read_csv(R + '/rerun/ntof/pass2/r5/cal/early_efficiency.csv')
for cl, nm in (('ded', 'eff_ded'), ('par', 'eff_par')):
    s = []
    for a in 'ACD':
        q = E[(E.arm == a) & (E.cls == cl)].sort_values('lo'); s.append(dict(type='points', name='chamber ' + a, color=a, x=r(np.sqrt(q.lo * q.hi)), y=r(100 * q.eff), e=r(100 * q.err)))
    OUT[nm] = dict(type='plot', h=290, aria='chamber efficiency after the flash', x=dict(min=1, max=32, log=True, ticks=[1, 2, 3, 5, 10, 20, 30], unit='ms', label='time since the γ flash [ms]'), y=dict(min=0, max=115, label='efficiency relative to late times [%]', ticks=[0, 25, 50, 75, 100]), series=s + [dict(type='hline', y=100, dash=True)])
L = pd.read_csv(R + '/rerun/ntof/pass2/r4/cal/live_fraction.csv'); s = []
for ru, op in (('79-81', True), ('82-162', False)):
    for cl, co, w in (('ded', 'A', 'large pulses'), ('par', 'D', 'small pulses')):
        q = L[(L.runs == ru) & (L.cls == cl)].sort_values('lo_ms'); s.append(dict(type='line', name=f"{w}, runs {ru.replace('-', ' to ')}", color=co, dash=op, x=r(np.sqrt(q.lo_ms * q.hi_ms)), y=r(100 * q.live_fraction), table=True))
OUT['live'] = dict(type='plot', h=300, aria='share of triggers recorded', x=dict(min=1, max=80, log=True, ticks=[1, 2, 3, 5, 10, 20, 40, 80], unit='ms', label='time since the γ flash [ms]'), y=dict(min=0, max=105, ticks=[0, 25, 50, 75, 100], label='share of triggers that DREAM recorded [%]'), series=s)
# 4. noise of the front ends
P = json.load(open(S + 'x17-pedestals.json')); t = np.array([dt.datetime.fromisoformat(x).timestamp() for x in P['stamps']]); s = []
for f in P['feus']:
    if f['view'] == 'x': s.append(dict(type='points', name='chamber ' + f['det'], color=f['det'], x=r(day(t), 5), y=r(f['res'])))
    y = np.array(f['res'], float); b = t < dt.datetime(2026, 7, 23, 13).timestamp(); print(f['label'], 'noise before %.2f after %.2f ratio %.2f' % (np.median(y[b]), np.median(y[~b]), np.median(y[~b]) / np.median(y[b])))
OUT['noise'] = dict(type='plot', h=280, aria='noise per pedestal run', x=X, y=dict(min=0, max=14, label='noise of a typical strip [ADC counts]'), series=s + [dict(type='vline', x=round(at(7, 23, 13), 3), label='readout clock changed', dy=12), dict(type='vband', x0=round(at(7, 26, 18, 7), 3), x1=round(at(8, 10, 10), 3), label='')])
json.dump(OUT, open(H + '/data/setup.json', 'w'), separators=(',', ':'), ensure_ascii=False)
# 5. the top view, drawn to scale from ear2_room/parts/setup.json and the pass 2 distances, put between the two marks in sections/01_setup.html
K = .5; X0, Y0 = 330, 285; px = lambda z: round(X0 + K * z, 1); py = lambda x: round(Y0 - K * x, 1)          # page right = +z, page up = +x, millimetres in the hall frame
def box(arm, u0, u1, w0, w1, st):
    """rectangle of an arm: u along the chamber, w outwards"""
    z0, z1, x0, x1 = {'A': (w0, w1, u0, u1), 'C': (-w1, -w0, u0, u1), 'D': (u0, u1, w0, w1), 'B': (u0, u1, -w1, -w0)}[arm]
    return f'<rect x="{px(z0)}" y="{py(x1)}" width="{round(K * (z1 - z0), 1)}" height="{round(K * (x1 - x0), 1)}" {st}/>'
SH = dict(A=-16.35, B=-15.75, C=17.3, D=15.5); PL = dict(A=(422.7, -118.07, 85.37), B=(420.2, -117.47, 85.97), C=(420.7, 119.02, -84.42), D=(424.2, 117.22, -86.22)); LQ = dict(A=(483.1, 6.3), B=(486.6, -13.4), C=(487.1, 17.4), D=(482.6, -8.3))
g = ['<svg viewBox="70 5 550 580" role="img" aria-label="Top view of the four arms around the capsule, to scale">']
for a in 'ABCD':
    c = f'var(--{a})'; face = 204.5 if a in 'AC' else 204.0
    g.append(box(a, SH[a] - 220, SH[a] + 220, face, face + 35.1, f'style="fill:{c};fill-opacity:.85"'))
    g.append(box(a, -250, 250, 319, 345, f'style="fill:{c};fill-opacity:.3;stroke:{c}"'))
    for u in PL[a][1:]: g.append(box(a, u - 100, u + 100, PL[a][0] - 10, PL[a][0] + 10, f'style="fill:none;stroke:{c};stroke-width:2"'))
    g.append(box(a, LQ[a][1] - 225, LQ[a][1] + 225, LQ[a][0] - 14.5, LQ[a][0] + 14.5, f'style="fill:{c};fill-opacity:.1;stroke:{c};stroke-dasharray:4 3"'))
cx, cy = px(-10), py(-15); g += [f'<circle cx="{cx}" cy="{cy}" r="{K * 12.5}" style="fill:var(--ink)"/>', f'<text x="{cx}" y="{cy + 24}" text-anchor="middle" class="k">capsule</text>', f'<text x="{cx}" y="{cy + 39}" text-anchor="middle">beam comes towards you</text>']
g += [f'<text x="{px(180)}" y="{py(0) + 4}" text-anchor="end" class="k">A</text>', f'<text x="{px(-180)}" y="{py(0) + 4}" class="k">C</text>', f'<text x="{px(0)}" y="{py(178) + 4}" text-anchor="middle" class="k">D</text>', f'<text x="{px(0)}" y="{py(-184)}" text-anchor="middle" class="k">B</text>']
for w, t, dy in ((222, 'chamber', 0), (332, 'SiPM wall', 17), (422, 'plastic bars', 34), (487, 'liquid', 51)):          # names above arm A
    y1 = py(250) - 62 + dy; g += [f'<line x1="{px(w)}" y1="{y1 + 4}" x2="{px(w)}" y2="{py(204 if w == 222 else 250 if w == 332 else 185 if w == 422 else 231) - 2}" style="stroke:var(--ink3)"/>', f'<text x="{px(w) + 5}" y="{y1 + 8}">{t}</text>']
g += [f'<line x1="80" y1="572" x2="{80 + K * 200}" y2="572" style="stroke:var(--ink);stroke-width:2"/>', '<text x="188" y="576">200 mm</text>', '</svg>']
F = H + '/sections/01_setup.html'
if os.path.exists(F):
    s = open(F).read(); a, b = s.index('<!--SVG-->'), s.index('<!--/SVG-->'); open(F, 'w').write(s[:a] + '<!--SVG-->' + '\n'.join(g) + s[b:])
