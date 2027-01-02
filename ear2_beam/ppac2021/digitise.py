"""Digitise the 2D PPAC profiles of A. Manna's talk (n_TOF meeting, 26 May 2023, slides 13-15) and compare their shape with our transport.
Shape numbers that do not depend on where the foil was mounted: centre of the area above 80 % minus centre of the area above 20 % ('lean'),
and the long axis of the area above 50 %.   python digitise.py --pdf slides.pdf --ps DIR_WITH_EAR2.bin --out DIR   (~20 s)
The slides need a CERN login and this repo is public: keep the output (numbers, figure, report) outside the repo."""
import argparse, subprocess, sys, tempfile
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image
from scipy.ndimage import gaussian_filter
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parents[1]))
from ear2_beam import optical_transport as T
PAGES = {'0.01-0.1 eV': 14, '100 eV-1 keV': 15, '1-10 MeV': 16}
BANDS = {'0.01-0.1 eV': (.01, .1), '100 eV-1 keV': (100, 1e3), '1-10 MeV': (1e6, 1e7), '10-100 MeV': (1e7, 1e8)}
e = np.linspace(-4, 4, 81); c = .5*(e[1:]+e[:-1]); X, Y = np.meshgrid(c, c, indexing='ij')


def read(f):
    """80 x 80 map from one plot image.  Frame -4..4 cm found from the dark frame lines; colours matched to the colour bar."""
    a = np.asarray(Image.open(f).convert('RGB')).astype(float); H, W = a.shape[:2]
    dark = a.max(2) < 120
    sx, sy = W/970, H/941
    x0, x1, y0, y1 = 97*sx, 873*sx, 94*sy, 846*sy                 # frame corners, read from the images
    bar = a[int(y0)+3:int(y1)-3, int(894*sx)][::-1]; lev = np.linspace(0, 1, len(bar))
    out = np.zeros((80, 80)); ok = np.ones((80, 80), bool)
    for i in range(80):
        for j in range(80):
            u, v = x0+(c[i]+4)/8*(x1-x0), y1-(c[j]+4)/8*(y1-y0)
            p = a[int(v)-2:int(v)+3, int(u)-2:int(u)+3].reshape(-1, 3); p = np.median(p, 0)
            q = ((bar-p)**2).sum(1); k = q.argmin()
            if p.min() > 235: out[i, j] = 0
            elif q[k] > 900: ok[i, j] = False
            else: out[i, j] = lev[np.abs(q-q[k]) < 1].mean()
    return out, ok


def shape(h):
    h = gaussian_filter(h, 1.5); h = h/np.sort(h.ravel())[-15:].mean()
    cen = lambda l: np.array([X[h > l].mean(), Y[h > l].mean()])*10
    d = cen(.8)-cen(.2); m = h > .5; C = np.cov(X[m], Y[m]); w, v = np.linalg.eigh(C)
    c2 = cen(.2)
    return dict(edge_x=c2[0], edge_y=c2[1], lean_x=d[0], lean_y=d[1], lean=np.hypot(*d), lean_dir=np.degrees(np.arctan2(d[1], d[0])), elong=(w[1]/w[0])**.5, axis=np.degrees(np.arctan2(v[1, 1], v[0, 1])) % 180)


def job(a):
    n, L, k, s = a; T.RMAX = 4.5
    R = T.transport(s, T.COLLIMATION['july2021'], L, 300, np.random.default_rng(k))
    return n, L, np.histogram2d(R[:, 0], R[:, 1], (e, e), weights=R[:, 4])[0]


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--pdf', required=True); ap.add_argument('--ps', required=True); ap.add_argument('--out', required=True); a = ap.parse_args()
    out = Path(a.out); rows = []; maps = {}
    with tempfile.TemporaryDirectory() as t:
        for n, p in PAGES.items():
            subprocess.run(['pdfimages', '-png', '-f', str(p), '-l', str(p), a.pdf, f'{t}/p{p}'], check=True)
            fs = [f for f in sorted(Path(t).glob(f'p{p}-*.png')) if 960 < Image.open(f).size[0] < 980]
            for who, f in (('PPAC', fs[0]), ('n_TOF transport', fs[1])):
                h, ok = read(f); r = shape(h)
                rows.append(dict(band=n, who=who, unread=int((~ok).sum()), mean_x=10*(h*X).sum()/h.sum(), mean_y=10*(h*Y).sum()/h.sum(), **r))
                maps[n, who] = h
    d = T.load(a.ps); E = d['E']*1e9; r = np.random.default_rng(0); J = []
    for n, (lo, hi) in BANDS.items():
        s = d[(E > lo) & (E < hi)]; s = s[r.permutation(len(s))[:60000]]
        J += [(n, 19.95, k, p) for k, p in enumerate(np.array_split(s, 3))]
    with Pool(6) as p:
        for n, L, h in p.map(job, J, chunksize=1):
            maps[n, 'ours'] = maps.get((n, 'ours'), 0)+h
            rows.append(dict(band=n, who='ours', mean_x=10*(h*X).sum()/h.sum(), mean_y=10*(h*Y).sum()/h.sum(), **shape(h)))
    D = pd.DataFrame(rows); print(D.round(2).to_string()); D.round(3).to_csv(out/'shape.csv', index=False)

    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    plt.rcParams['font.size'] = 10.5; fig, ax = plt.subplots(1, 3, figsize=(11, 4), sharey=True)
    for k, n in enumerate(PAGES):
        for who, col in (('PPAC', '#d1495b'), ('ours', '#2a78d6')):
            h = gaussian_filter(maps[n, who], 1.5); h = h/np.sort(h.ravel())[-15:].mean(); q = shape(maps[n, who])
            ax[k].contour(10*c-q['edge_x'], 10*c-q['edge_y'], h.T, [.2, .5, .8], colors=col, linewidths=1.6)
            ax[k].plot([], [], color=col, label={'PPAC': 'PPAC, measured', 'ours': 'our transport'}[who])
        ax[k].set(title=n, xlabel='x (mm)', xlim=(-25, 25), ylim=(-25, 25)); ax[k].set_aspect('equal'); ax[k].plot(0, 0, '+', color='.5')
    ax[0].set_ylabel('y (mm), proton direction'); ax[0].legend(frameon=False, fontsize=9, loc='upper left'); fig.tight_layout(); fig.savefig(out/'ppac.png', dpi=150)
