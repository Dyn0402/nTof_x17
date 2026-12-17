"""s07_rates.py -- the model-light loss rate of the RAW CF4 columns (run71, three drift fields) with its systematics,
and the two checks that need no gas model: (1) no undershoot after the column, (2) the same rate per unit TIME at three
drift velocities."""
import sys, os, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
DATA = os.environ.get('PAPER1_ATTACH_DATA', os.path.join(os.environ.get('WORK_DATA', '/media/ucla/work'), 'paper1_attach'))
sys.path.insert(0, HERE)
import s02_slope as S
T = S.T
KEYS = [('run71_raw__raw700', 700), ('run71_raw__raw450', 450), ('run71_raw__raw275', 275)]


def jk_err(v):
    nb = len(v); return np.sqrt((nb - 1) / nb * ((v - v.mean()) ** 2).sum())


def col(key, arm='all', hx=2, hy=8, sat=False):
    Z = dict(np.load(os.path.join(S.ST, key + '.npz')))
    yx, jx = S.curves(Z, 'x', arm, hx, sat); yy, jy = S.curves(Z, 'y', arm, hy, sat)
    return yx, jx, yy, jy


def norm(y):
    return y / np.mean(y[(T >= 1080) & (T <= 1260)])


out = {}
print('--- baseline: X +-2 strips, Y +-8 strips, window [start+350, end-300] (or to 3700 ns when the column leaves the record)')
for key, V in KEYS:
    yx, jx, yy, jy = col(key)
    ts, te = S.edges(yx)
    t0 = ts + 350; t1 = (te - 300) if te else 3700.0
    rx = S.rate(yx, t0, t1)[0]; ry = S.rate(yy, t0, t1)[0]
    rxj = np.array([S.rate(q, t0, t1)[0] for q in jx]); ryj = np.array([S.rate(q, t0, t1)[0] for q in jy])
    rm = 0.5 * (rx + ry); em = jk_err(0.5 * (rxj + ryj))
    # window systematic
    alt = []
    for a in (250, 350, 450, 550):
        for b in ((250, 300, 400) if te else (3700, 3400, 3000)):
            u0 = ts + a; u1 = (te - b) if te else b
            alt.append(0.5 * (S.rate(yx, u0, u1)[0] + S.rate(yy, u0, u1)[0]))
    alt = np.array(alt)
    # strip-window systematic and saturated events kept
    w = [0.5 * (S.rate(col(key, hx=hx, hy=hy)[0], t0, t1)[0] + S.rate(col(key, hx=hx, hy=hy)[2], t0, t1)[0]) for hx, hy in ((4, 12), (8, 16))]
    ys = col(key, sat=True); rs = 0.5 * (S.rate(ys[0], t0, t1)[0] + S.rate(ys[2], t0, t1)[0])
    print(f'{V} V: start {ts:.0f} end {te}  window [{t0:.0f},{t1:.0f}]   r_x {rx:.3f} +- {jk_err(rxj):.3f}   r_y {ry:.3f} +- {jk_err(ryj):.3f}   '
          f'mean {rm:.3f} +- {em:.3f} /us   (x-y diff {rx - ry:+.3f} +- {jk_err(rxj - ryj):.3f})')
    print(f'       window variants: {alt.min():.3f} .. {alt.max():.3f} (rms {alt.std():.3f});  wider strip sums: {w[0]:.3f}, {w[1]:.3f};  saturated kept: {rs:.3f}')
    out[V] = dict(r=rm, e=em, rx=rx, ry=ry, win=alt.std(), wide=w, sat=rs, ts=ts, te=te)
    if te:
        # undershoot after the column: mean of the stack 300-700 ns after the end (plateau = 1), against a CR droop of the same rate
        yn = norm(0.5 * (norm(yx) + norm(yy))); jn = np.array([norm(0.5 * (norm(a) + norm(b))) for a, b in zip(jx, jy)])
        m = (T >= te + 360) & (T <= te + 900)
        u = yn[m].mean(); eu = jk_err(jn[:, m].mean(1))
        Tc = te - ts; exp_u = -(1 - np.exp(-rm * 1e-3 * Tc))
        print(f'       after the column ({te + 360:.0f}-{min(te + 900, 3780):.0f} ns): level {u:+.3f} +- {eu:.3f} of the plateau;  a CR droop of {rm:.2f}/us over T = {Tc:.0f} ns would leave {exp_u:+.2f}')
        pre = (T <= 420); print(f'       before the column (0-420 ns): {yn[pre].mean():+.4f} +- {jk_err(jn[:, pre].mean(1)):.4f}')
v = np.array([out[V]['r'] for _, V in KEYS]); e = np.array([out[V]['e'] for _, V in KEYS]); w = 1 / e ** 2
m = (v * w).sum() / w.sum(); print(f'\nthree fields: weighted mean r = {m:.3f} +- {1 / np.sqrt(w.sum()):.3f} /us, chi2 for one common rate {(((v - m) / e) ** 2).sum():.1f}/2')
print(f'   lifetime tau = {1 / m:.2f} us;  survival over the 700 V column: exp(-r T) with T = 2.04 us: {np.exp(-m * 2.04):.2f}')
# the alternative: a loss per unit LENGTH (fixed at 700 V) predicts r proportional to v
vd = {700: 13.46, 450: 8.11, 275: 4.79}          # Magboltz v at the fitted composition (gasfit.json); only ratios used
pl = np.array([out[700]['r'] * vd[V] / vd[700] for _, V in KEYS])
print('   per-length hypothesis (rate scales with v):', np.round(pl, 3), ' chi2 on 450 and 275 V:', round(float((((v - pl) / e) ** 2)[1:].sum()), 1), '/2')
print('   Magboltz eta*v at the three-field fit (226 ppm): 0.291, 0.270, 0.251;  chi2:', round(float((((v - np.array([0.291, 0.270, 0.251])) / e) ** 2).sum()), 1), '/3')
json.dump({str(k): {q: (float(x) if not isinstance(x, list) else x) for q, x in d.items() if x is not None} for k, d in out.items()}, open(os.path.join(HERE, 'results') + '/s07_rates.json', 'w'), indent=1)
