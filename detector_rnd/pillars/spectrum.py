"""Blind 2-D power spectrum of the charge residual: any periodic structure, any pitch / shape / orientation.
Power is normalised to the per-mode expectation from the residual variance (Exp(1) for no signal)."""
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import search as SR
def spec(x, y, r, b=.1, pad=2):
    x = x - x.min(); y = y - y.min(); i, j = (x / b).astype(int), (y / b).astype(int); n = int(pad * max(i.max(), j.max()) + 2); n += n % 2
    M = np.zeros((n, n), np.float32); np.add.at(M, (i, j), r); F = np.abs(np.fft.rfft2(M)) ** 2 / (r * r).sum(); f = np.fft.fftfreq(n, b), np.fft.rfftfreq(n, b); return f, F
def run(nm, x, y, r, fmax=1.15, fmin=.08, top=12):
    f, F = spec(x, y, r); FX, FY = np.meshgrid(*f, indexing='ij'); k = np.hypot(FX, FY); ok = (k < fmax) & (k > fmin); P = np.where(ok, F, 0)
    ax = (np.abs(FX) < .02) | (np.abs(FY) < .02)
    print(f'\n{nm}: n {len(r)} modes {ok.sum()} median power {np.median(F[ok]):.2f} (expect 0.69)')
    for lab, m in (('off-axis', ~ax), ('on-axis', ax)):
        Q = np.where(m, P, 0).copy(); L = []
        for _ in range(top if lab == 'off-axis' else 8):
            a = np.unravel_index(Q.argmax(), Q.shape); fx, fy = f[0][a[0]], f[1][a[1]]; L.append(f'({fx:+.3f},{fy:+.3f})/mm P={Q[a]:.1f}')
            Q[(np.abs(FX - fx) < .03) & (np.abs(FY - fy) < .03)] = 0
        print(f'  {lab} peaks:', '; '.join(L))
    for p in (4.68, 5.0):
        print(f'  at pitch {p}:', ', '.join(f'({m},{n}) {F[np.ix_(np.abs(f[0]-m/p)<.012, np.abs(f[1]-n/p)<.012)].max():.1f}' for m, n in ((1,0),(0,1),(1,1),(-1,1),(2,0),(0,2),(2,1),(1,2),(-2,1),(-1,2),(2,2),(-2,2))))
if __name__ == '__main__':
    ch = sys.argv[1]
    if ch == 'SPS':
        import sps_joint as J
        for s in ('own', 'tel'):
            L = [J.get(k, s) for k in ('53', '63', '66')]; x, y, r = (np.concatenate([l[i] for l in L]) for i in range(3)); run('SPS 53+63+66 ' + s, x, y, r)
    else:
        (x, y, tx, ty, r), D2, gap, sp = SR.data(ch); from sps_joint import demean1d
        m = np.hypot(tx, ty) < .12; r = demean1d(x, y, r, .39); run(ch + ' all, at mid-charge (z=8 mm)', x + 8 * tx, y + 8 * ty, r - r.mean()); run(ch + ' near-vertical', (x + 8 * tx)[m], (y + 8 * ty)[m], r[m] - r[m].mean())
