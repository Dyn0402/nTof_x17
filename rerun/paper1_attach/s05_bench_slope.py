"""s05_bench_slope.py -- loss rate on the bench stacks (s04_bench.py): straight line through ln(stack) on the plateau
interior [start + A, end - B].  start = half height of the leading edge; end = start + T of the bench box fit (fit_v2),
and the window never passes the last sample that every track covers.  Jackknife over blocks of tracks."""
import numpy as np, os, json
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
DATA = os.environ.get('PAPER1_ATTACH_DATA', os.path.join(os.environ.get('WORK_DATA', '/media/ucla/work'), 'paper1_attach'))
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
Z = np.load(DATA + '/bench/bench_stacks.npz')
G = Z['grid']
NAMES = ('A_300V', 'A_500V', 'A_700V', 'A_900V', 'A_1100V', 'E_long')
FIELD = {'A_300V': 106, 'A_500V': 177, 'A_700V': 248, 'A_900V': 319, 'A_1100V': 390, 'E_long': 197}
def rate(y, t0, t1):
    m = (G >= t0) & (G <= t1) & np.isfinite(y) & (y > 0)
    return -np.polyfit(G[m], np.log(y[m]), 1)[0] * 1e3, int(m.sum())
res = {}
for name in NAMES:
    y, jk = Z[f'{name}_y'], Z[f'{name}_jk']; nb = len(jk)
    yy = np.nan_to_num(y); pk = yy.max(); i = int(np.argmax(yy >= 0.5 * pk)); ts = float(np.interp(0.5 * pk, [yy[i-1], yy[i]], [G[i-1], G[i]]))
    te = ts + float(Z[f'{name}_T']); tlast = float(G[np.where(np.isfinite(y) & (y > 0))[0][-1]])
    print(f"{name}: {int(Z[name + '_n'])} tracks, {FIELD[name]} V/cm, start {ts:.0f}, end {te:.0f} (T fit {float(Z[name + '_T']):.0f}), last common sample {tlast:.0f}")
    for A, Bm in ((300, 300), (350, 300), (300, 250), (250, 250)):
        t0 = ts + A; t1 = min(te - Bm, tlast - 30)
        if t1 - t0 < 200:
            print(f'   [start+{A}, end-{Bm}]: plateau interior shorter than 200 ns, skipped'); continue
        r, n = rate(y, t0, t1); rj = np.array([rate(q, t0, t1)[0] for q in jk])
        er = np.sqrt((nb - 1) / nb * ((rj - rj.mean()) ** 2).sum())
        res.setdefault(name, []).append((A, Bm, t0, t1, r, er))
        print(f'   [start+{A}, end-{Bm}] = [{t0:.0f},{t1:.0f}] n={n}:  r = {r:+.3f} +- {er:.3f} /us')
def comb(sel, lab, idx=0):
    v = np.array([res[n][idx][4] for n in sel if n in res]); s = np.array([res[n][idx][5] for n in sel if n in res])
    w = 1 / s ** 2; m = (v * w).sum() / w.sum(); em = 1 / np.sqrt(w.sum()); chi = (((v - m) / s) ** 2).sum()
    print(f'{lab}: weighted mean r = {m:+.3f} +- {em:.3f} /us  (chi2 {chi:.1f}/{len(v)-1});  one-sided 95 % upper limit {m + 1.645 * em:.3f} /us')
    return m, em
out = {n: dict(field=FIELD[n], r=res[n][0][4], e=res[n][0][5], window=res[n][0][2:4]) for n in NAMES if n in res}
out['mean_A'] = comb([n for n in NAMES if n.startswith('A_')], 'chamber A, five fields (first usable window each)')
out['mean_all'] = comb(NAMES, 'chamber A five fields + chamber E')
json.dump(out, open(os.path.join(HERE, 'results') + '/s05_bench.json', 'w'), indent=1)
