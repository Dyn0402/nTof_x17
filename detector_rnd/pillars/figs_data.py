"""Data figures of the pillar report (report.html)."""
import os, sys, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(HERE, '..', '..', 'sept26_prelim_analysis')]
import figstyle as fs, matplotlib.pyplot as plt, pandas as pd
from matplotlib.patches import Circle
W = '/media/ucla/work/pillars/'; FG = os.path.join(HERE, 'figures'); J = lambda f: json.load(open(W + f)); fs.use()
COL = dict(fs.DET_COLOR, E='#E69F00'); MK = dict(fs.DET_MARKER, E='v')
def save(fig, n, df): fig.savefig(f'{FG}/{n}.png', dpi=170, bbox_inches='tight'); df.to_csv(f'{FG}/{n}.csv', index=False); plt.close(fig)
def hexa(a=4.494): return [(x, y) for x in (0, np.sqrt(3) * a) for y in (0, a)] + [(np.sqrt(3) / 2 * a, a / 2)]
def lattice():
    z = np.load(W + 'folded.npz'); fig, ax = plt.subplots(figsize=(6.8, 3.7)); from scipy.ndimage import maximum_filter; im = ax.pcolormesh(z['kx'], z['ky'], maximum_filter(z['pow'], 5), cmap='Purples', vmin=0, vmax=40, shading='nearest'); cb = fig.colorbar(im, ax=ax, pad=.02); cb.set_label('local peak power (noise mean = 1)')
    g = 1 / (4.494 * np.sqrt(3) / 2)
    for t in (0, 60, 120, 180): ax.add_patch(Circle((g * np.cos(np.radians(t)), g * np.sin(np.radians(t))), .016, fill=False, ec=fs.TRACK, lw=1.4))
    for p in ((1 / 4.68, 0), (-1 / 4.68, 0), (0, 1 / 4.68)): ax.add_patch(Circle(p, .016, fill=False, ec=fs.INK, lw=1.1, ls=':'))
    ax.set(xlabel='spatial frequency along x (1/mm)', ylabel='along y (1/mm)', ylim=(0, .33), xlim=(-.34, .34)); ax.grid(False); ax.set_aspect('equal'); ax.set_title('Chamber A: the charge follows a triangular lattice', loc='left', fontsize=10)
    ax.text(-.33, .302, 'red: triangular, 4.49 mm spacing     dotted: square, 4.68 mm (Gerber)', fontsize=8.5, color=fs.INK); save(fig, 'lattice', pd.DataFrame(dict(lattice=['triangular 4.494 mm'], k_per_mm=[g])))
def maps():
    z = np.load(W + 'folded.npz'); fig, axs = plt.subplots(1, 4, figsize=(12.5, 2.9), gridspec_kw=dict(wspace=.42)); D = []
    for ax, c in zip(axs, 'ABCE'):
        m = z['map_' + c]; m = 100 * (np.exp(m - np.percentile(m, 80)) if c != 'E' else m); m = np.tile(m, (2, 1)); im = ax.imshow(m, origin='lower', extent=(0, np.sqrt(3) * 4.494, 0, 2 * 4.494), cmap='viridis', vmin=60, vmax=100 if c != 'E' else 92); ax.grid(False); ax.set_title(('Chamber ' + c + (': charge (%)' if c != 'E' else ': efficiency (%)')), fontsize=10, loc='left'); ax.set_xlabel('x in the cell (mm)'); fig.colorbar(im, ax=ax, fraction=.06, pad=.03); D.append(pd.DataFrame(m).assign(chamber=c))
    axs[0].set_ylabel('y in the cell (mm)'); save(fig, 'folded', pd.concat(D))
def profiles():
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.8), gridspec_kw=dict(wspace=.22)); D = []
    for c in 'ABC':
        p = np.array(J(f'dead_{c}.json')['profile']); o = np.average(p[-4:, 1] - p[-4:, 3], weights=1 / p[-4:, 2] ** 2); y = 100 * np.exp(p[:, 1] - o); R = J(f'dead_{c}.json')['R']['0.35'][0]; axs[0].errorbar(p[:, 0], y, y * p[:, 2], fmt=MK[c], color=COL[c], ms=5, label=f'{c}, Ø {2*R:.2f} mm'); axs[0].plot(p[:, 0], 100 * np.exp(p[:, 3]), color=COL[c], lw=1.6); D.append(pd.DataFrame(dict(set=c, d=p[:, 0], charge=y, err=y * p[:, 2], model=100 * np.exp(p[:, 3]))))
    axs[0].legend(title='points: data, lines: shadow of a disc', fontsize=8.5, title_fontsize=8.5, loc='lower right'); axs[0].set_title('Bench cosmics, near-vertical tracks', loc='left', fontsize=10.5); axs[0].set_ylabel('charge collected (%)')
    p = np.array(J('sps_radius.json')['profile']); axs[1].errorbar(p[:, 0], 100 * p[:, 1], 100 * p[:, 2], fmt=MK['E'], color=COL['E'], ms=5, label='median amplitude (a miss counts as 0)'); e = J('sps_eff.json'); q = np.array(e['profile']); axs[1].errorbar(q[:, 0], 100 * (1 + q[:, 1] / e['eff0']), 100 * q[:, 2] / e['eff0'], fmt='o', mfc='white', mec=fs.ACCENT, mew=1.4, color=fs.ACCENT, ms=5, label='efficiency'); axs[1].set_title('SPS beam at normal incidence, chamber E', loc='left', fontsize=10.5); axs[1].legend(fontsize=8.5, loc='lower right'); axs[1].set_ylabel('relative to far from the pillars (%)')
    D += [pd.DataFrame(dict(set='E SPS amplitude', d=p[:, 0], charge=100 * p[:, 1], err=100 * p[:, 2])), pd.DataFrame(dict(set='E SPS efficiency', d=q[:, 0], charge=100 * (1 + q[:, 1] / e['eff0']), err=100 * q[:, 2] / e['eff0']))]
    for a in axs: a.set(xlabel='distance to the nearest pillar centre (mm)', ylim=(30, 108), xlim=(0, 2.6))
    save(fig, 'profiles', pd.concat(D))
def sizemap():
    fig, axs = plt.subplots(1, 3, figsize=(10, 3.2), gridspec_kw=dict(wspace=.15)); D = []
    for ax, c in zip(axs, 'ABC'):
        m = J(f'map_{c}.json'); R = 2 * np.array(m['R']); E = 2 * np.array(m['e']); im = ax.pcolormesh(m['ex'], m['ey'], R, cmap='Purples', vmin=.9, vmax=1.9, edgecolors='w', lw=2); ax.grid(False); ax.set_aspect('equal'); ax.set_title(f'Chamber {c}', loc='left', fontsize=10.5); ax.set_xlabel('x (mm)')
        for j in range(4):
            for i in range(4): ax.text(np.mean(m['ex'][i:i + 2]), np.mean(m['ey'][j:j + 2]), f'{R[j, i]:.2f}', ha='center', va='center', fontsize=9, color='white' if R[j, i] > 1.5 else fs.INK); D.append((c, i, j, R[j, i], E[j, i]))
    axs[0].set_ylabel('y (mm)'); cb = fig.colorbar(im, ax=axs, fraction=.025, pad=.02); cb.set_label('effective diameter (mm)'); save(fig, 'sizemap', pd.DataFrame(D, columns='chamber ix iy diameter_mm err_mm'.split()))
def costs():
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.7), gridspec_kw=dict(wspace=.25)); D = []
    for c in 'ABCD':
        q = J(f'effb_{c}.json')['all angles|detected']; R = J(f'dead_{c}.json'); cov = 100 * np.pi * R['R']['0.35'][0] ** 2 / R['area']; axs[0].errorbar(cov, 100 * q[3], 100 * q[4], fmt=MK[c], color=COL[c], ms=7); axs[0].annotate(c, (cov, 100 * q[3]), xytext=(7, 4), textcoords='offset points'); D.append(('eff', c, cov, 100 * q[3], 100 * q[4]))
    e = J('sps_eff.json'); cov = 100 * np.pi * .46 ** 2 / 17.5; axs[0].errorbar(cov, 100 * e['avg'], 16e-2, fmt=MK['E'], color=COL['E'], ms=7); axs[0].annotate('E (SPS, low gain)', (cov, 100 * e['avg']), xytext=(-2, -15), textcoords='offset points', fontsize=9); D.append(('eff', 'E SPS', cov, 100 * e['avg'], .16)); axs[0].axhline(0, color=fs.MUTED, lw=.8); axs[0].set(xlabel='area shadowed by the pillars (%)', ylabel='efficiency due to the pillars (points)', xlim=(2.5, 11.5), ylim=(-4, 2)); axs[0].set_title('Efficiency', loc='left', fontsize=10.5)
    for c in 'AB':
        r = np.array(J(f'cost_{c}.json')['res'])
        for k, v, st in ((2, 'x', '-'), (4, 'y', '--')): axs[1].errorbar(100 * r[:, 0], r[:, k], r[:, k + 1], fmt=MK[c], ls=st, color=COL[c], ms=5, lw=1.4, mec=COL[c], mew=1.4, mfc='white' if v == 'y' else COL[c], label=f'{c}, {v} view'); D += [('angle ' + v, c, 100 * a, b, e_) for a, b, e_ in zip(r[:, 0], r[:, k], r[:, k + 1])]
    axs[1].set(xlabel='share of the track in a pillar shadow (%)', ylabel='angle spread against M3 (°)', ylim=(0, 1.5), xlim=(-.5, 27)); axs[1].legend(fontsize=8.5, ncol=2, loc='lower right'); axs[1].set_title('Angle', loc='left', fontsize=10.5); save(fig, 'costs', pd.DataFrame(D, columns='quantity chamber x value err'.split()))
def reserve():
    fig, ax = plt.subplots(figsize=(6.8, 3.9)); D = []
    for c in 'ABCD':
        r = np.array(J(f'effb_{c}.json')['reserve']); ax.plot(r[:, 5], 100 * r[:, 3], MK[c], color=COL[c], ms=5, label=c); D.append(pd.DataFrame(dict(chamber=c, V=r[:, 0], charge=r[:, 5], eff_no_discharge=100 * r[:, 3], eff=100 * r[:, 2], discharge=100 * r[:, 4])))
    ax.set_xscale('log'); ax.set(xlabel='median charge per view (ADC sum)', ylabel='efficiency, discharge events removed (%)', ylim=(60, 100)); ax.legend(title='chamber', fontsize=9, loc='lower right'); save(fig, 'reserve', pd.concat(D))
if __name__ == '__main__':
    for f in (lattice, maps, profiles, sizemap, costs, reserve): f()
