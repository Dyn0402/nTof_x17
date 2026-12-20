"""Mask grid against the grid in the data (chamber A), and the June 2026 pillar photographed from below."""
from figs_data import *
import hexfit as HF
from hexlat import Lat
from scipy.ndimage import gaussian_filter
from PIL import Image
def main():
    x, y, tx, ty, r, *_ = HF.data('A'); m = np.hypot(tx, ty) < .2; X, Y, r = x[m] + 8 * tx[m], y[m] + 8 * ty[m], r[m]; r = r - r.mean(); fig, ax = plt.subplots(1, 3, figsize=(11.6, 3.7), gridspec_kw=dict(wspace=.42))
    def fold(LX, LY, u, v, w, n=30):
        ix, iy = (np.mod(u, LX) / LX * n).astype(int) % n, (np.mod(v, LY) / LY * n).astype(int) % n; S = np.zeros((n, n)); C = S.copy(); np.add.at(S, (iy, ix), w); np.add.at(C, (iy, ix), 1); f = lambda q: gaussian_filter(q, 1., mode='wrap'); return f(S) / f(C)
    g = fold(4.68, 4.68, X - 199.29, Y - 199.29, r); l = Lat('A'); a = l.a; u = np.c_[X - l.x0 - l.p[3], Y - l.y0 - l.p[4]] @ l.G.T; q = (u - np.floor(u)) @ np.array([[a * np.sqrt(3) / 2, -a / 2], [0, a]]); h = fold(np.sqrt(3) * a, a, np.r_[q[:, 0], q[:, 0] + a * np.sqrt(3) / 2], np.r_[q[:, 1], q[:, 1] + a / 2], np.r_[r, r])
    for k, (M, LX, LY, t) in enumerate(((g, 4.68, 4.68, 'Mask file: square, 4.68 mm'), (h, np.sqrt(3) * a, a, 'Data: triangular, 4.49 mm'))):
        M = 100 * np.exp(M - np.percentile(h, 80)); im = ax[k].imshow(np.tile(M, (2, 2 if k == 0 else 1)), origin='lower', extent=(0, 2 * LX if k == 0 else LX, 0, 2 * LY), cmap='viridis', vmin=70, vmax=100); ax[k].grid(False); ax[k].set_title(t, loc='left', fontsize=9.5); ax[k].set_xlabel('x in the cell (mm)')
        if k == 0: [ax[0].add_patch(Circle((2.34 + i * 4.68, 2.34 + j * 4.68), .3, fill=False, ec='w', lw=1.3)) for i in (0, 1) for j in (0, 1)]
        cb = fig.colorbar(im, ax=ax[k], fraction=.046, pad=.03)
    ax[0].set_ylabel('y in the cell (mm)'); cb.set_label('charge (%)')
    im = Image.open('/media/ucla/work/x17_construction/microscope_2026-12-15/image mx17 mitu 1226/ploted mesh/bot.tif').convert('L'); s = 3.95 if im.width < 1000 else 3.95; W_, H_ = im.width * s / 1e3, im.height * s / 1e3; print(im.size, W_, H_); ax[2].imshow(np.array(im), cmap='gray', extent=(0, W_, H_, 0)); ax[2].grid(False); cx, cy = .5215 * W_, .552 * H_
    for D, c in ((1.25, COL['E']), (.76, COL['A'])): ax[2].add_patch(Circle((cx + (0.01 if D < 1 else 0), cy - (.03 if D < 1 else 0)), D / 2, fill=False, ec=c, lw=1.8)); 
    ax[2].text(.05, .13, 'Ø 1.25 mm: film under the mesh', color=COL['E'], fontsize=8.5, weight='bold', bbox=dict(fc='k', ec='none', alpha=.6)); ax[2].text(.05, H_ - .08, 'Ø 0.76 mm: solid pillar', color='#6db6ea', fontsize=8.5, weight='bold', bbox=dict(fc='k', ec='none', alpha=.6)); ax[2].set_title('June 2026 pillar from below', loc='left', fontsize=9.5); ax[2].set_xlabel('mm'); ax[2].set_xlim(0, W_); ax[2].set_ylim(H_, 0)
    save(fig, 'grids', pd.DataFrame(dict(fold=['square 4.68', 'triangular 4.494'], min=[np.exp(g.min() - np.percentile(h, 80)), np.exp(h.min() - np.percentile(h, 80))])))
if __name__ == '__main__': main()
