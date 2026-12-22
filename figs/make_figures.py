#!/usr/bin/env python3
"""Figures of the MPGD2026 proceedings, from the conference talk, re-drawn at print size.

    ../../../.venv/bin/python make_figures.py            # all
    ../../../.venv/bin/python make_figures.py --only imaging

The state shown is the one of the talk (3 September 2026), on Dylan's request (hub note "MPGD26_Proceedings_Notes",
2026-12-22), and not the later calibrations of Paper I. Four kinds of source:

  re-run      the drawing script of the talk runs again (plan view, exploded chamber)
  numbers     the committed numbers of the talk are drawn again (angular resolution, recovery time)
  read back   the August tables no longer exist (efficiency map, run_145 tracks). The pixels of the data area are taken
              from the picture in the uploaded deck, and only the axes and labels are new. Histograms are read back to
              counts, and the script prints the total next to the number of tracks quoted on the slide
  picture     a render of the talk with new labels (capsule, micro-TPC operation)
"""
import argparse
import csv
import io
import json
import os
import sys
import zipfile

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize
from matplotlib.patches import Circle, Rectangle
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
TALK = os.path.join(REPO, 'mpgd26')
OUT = os.path.join(HERE, '..', 'figures')
DECK = os.path.join(TALK, 'slides', 'uploaded_slides', 'neff_x17_ntof_mpgd26.pptx')
sys.path.insert(0, TALK)

W = 5.95                      # text width of jinstpub on A4 [in]
BLUE, ORANGE, GREEN, RED, PURPLE = '#0072b2', '#d55e00', '#009e73', '#c0392b', '#8b3a8f'
INK, MUTED = '#1a1a1a', '#5f6b7a'


def style():
    plt.rcdefaults()
    plt.rcParams.update({
        'font.family': 'sans-serif', 'font.size': 7.5, 'axes.labelsize': 7.5, 'axes.titlesize': 7.5,
        'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7, 'axes.linewidth': 0.6,
        'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
        'xtick.direction': 'in', 'ytick.direction': 'in', 'lines.linewidth': 1.0, 'pdf.fonttype': 42,
        'figure.dpi': 100, 'savefig.dpi': 450})


def deck(n):
    with zipfile.ZipFile(DECK) as z:
        name = next(x for x in z.namelist() if x.startswith(f'ppt/media/image{n}.'))
        return np.array(Image.open(io.BytesIO(z.read(name))).convert('RGB'))


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + '.pdf'))
    plt.close(fig)
    print('->', name + '.pdf')


def panel(ax, s, **kw):
    ax.text(kw.pop('x', 0.0), kw.pop('y', 1.02), f'({s})', transform=ax.transAxes, fontsize=8, fontweight='bold',
            ha='left', va='bottom', **kw)


# ---------------------------------------------------------------- setup: slide 15.10 and the capsule of slide 15.1
def fig_setup():
    import make_ntof_plan as MP
    import scenes_ntof as N
    from matplotlib.patheffects import withStroke
    ev = N.load_event()
    style()
    fig = plt.figure(figsize=(W, 2.7))
    ax = fig.add_axes([0.03, 0.10, 0.46, 0.89])
    ax.set_aspect('equal')
    for arm in N.ARMS:
        MP.draw_chamber(ax, arm)
        MP.draw_sipm(ax, arm)
        MP.draw_plastics(ax, arm)
        MP.draw_ls(ax, arm)
    MP.draw_capsule(ax)
    MP.draw_event(ax, ev)
    for ln in ax.lines:
        ln.set_linewidth(ln.get_linewidth() * 0.5)
    sipm = matplotlib.colors.to_rgb(MP.COL['sipm'])
    for p in ax.patches:
        bar = np.allclose(p.get_facecolor()[:3], sipm)          # 3 mm bars: the outline would hide the colour
        p.set_linewidth(1.0 if bar else p.get_linewidth() * 0.5)
        if bar:
            p.set_edgecolor(MP.COL['sipm'])
    H = MP.HALF
    ax.set_xlim(-H, H)
    ax.set_ylim(H, -H)
    ax.axis('off')
    halo = [withStroke(linewidth=2, foreground='white')]
    for t, x, z, r in (('C', 0, -285, 0), ('A', 0, 285, 0), ('B', -285, 0, 0), ('D', 285, 0, 0)):
        ax.text(x, z, t, ha='center', va='center', fontsize=9, fontweight='bold', color=INK, rotation=r,
                path_effects=halo, zorder=20)
    for leg in MP.leg_summary(ev):
        d = np.array([leg['dir'][0], leg['dir'][2]])
        d /= np.linalg.norm(d)
        q = d * 115 + np.array([-d[1], d[0]]) * 44 * (1 if leg['particle'] == 'e-' else -1)
        ax.text(*q, '$e^-$' if leg['particle'] == 'e-' else '$e^+$', ha='center', va='center', fontsize=9,
                color=N.track_color(leg['particle']), zorder=20, path_effects=halo)
    ax.text(-20, 45, '$^3$He', ha='right', va='center', fontsize=7.5, zorder=20)
    ax.plot([-H + 20, -H + 220], [H - 25, H - 25], color=INK, lw=1.4, solid_capstyle='butt')
    ax.text(-H + 120, H - 38, '200 mm', ha='center', va='bottom', fontsize=7)
    ax.text(-H, -H + 5, '(a)', fontsize=8, fontweight='bold', va='top')
    h = MP.key_handles()
    names = ['drift gas', 'readout board', 'SiPM wall', 'plastic', 'liquid']
    for a, b in zip(h, names):
        a.set_label(b)
        a.set_linewidth(0.4)
    fig.legend(handles=h, loc='lower left', bbox_to_anchor=(0.0, 0.0), ncol=5, frameon=False, fontsize=7,
               handlelength=1.1, handleheight=0.9, columnspacing=0.9, handletextpad=0.4)

    # capsule: the render of slide 15.1 without its labels
    im = deck(30)
    cx0, cx1, cy0, cy1 = 395, 665, 300, 1150
    ax = fig.add_axes([0.70, 0.02, 0.15, 0.96])
    ax.imshow(im[cy0:cy1, cx0:cx1], extent=[cx0, cx1, cy1, cy0], interpolation='lanczos')
    ax.set_xlim(cx0, cx1)
    ax.set_ylim(cy1, cy0)
    ax.axis('off')

    # the leaders are those of the slide, cut at the edge of the picture: continue them to the new labels
    for txt, side, y in (('$^3$He at 500 bar,\n20 mm bore,\n40 mm long', 'l', 638), ('neutron\nbeam', 'l', 1027),
                         ('aluminum,\n0.6 mm', 'r', 619), ('carbon fiber,\n0.9 mm', 'r', 857)):
        e, x = (cx0, cx0 - 22) if side == 'l' else (cx1, cx1 + 22)
        ax.plot([e, x], [y, y], color='#4a5560', lw=0.7, clip_on=False)
        ax.text(x + (-6 if side == 'l' else 6), y, txt, ha='right' if side == 'l' else 'left', va='center',
                fontsize=7, linespacing=1.2)
    fig.text(0.575, 0.955, '(b)', fontsize=8, fontweight='bold', va='top')
    save(fig, 'setup')


# ---------------------------------------------------------------- chamber: slides 7 and 8
def fig_chamber():
    render = os.path.join(TALK, 'figures', 'chamber_exploded_light.png')
    if not os.path.exists(render):
        sys.exit('run first: cd mpgd26 && ../.venv/bin/python make_chamber.py --no-slide')
    style()
    fig = plt.figure(figsize=(W, 2.35))
    im = np.array(Image.open(render).convert('RGB'))          # 2400 x 1980
    x0, x1 = 560, 2150
    ax = fig.add_axes([0.15, 0.0, 0.32, 0.985])
    ax.imshow(im[:, x0:x1], extent=[x0, x1, im.shape[0], 0], interpolation='lanczos')
    ax.set_xlim(x0, x1)
    ax.axis('off')
    for txt, xy, y in (('drift cathode', (608, 140), 110), ('drift gap, 30 mm', (625, 620), 560),
                       ('mesh', (655, 1165), 1010), ('resistive strips', (650, 1310), 1190),
                       ('pads', (655, 1432), 1370), ('Y strips', (658, 1555), 1545), ('X strips', (662, 1675), 1715),
                       ('board', (670, 1870), 1890)):
        ax.annotate(txt, xy=xy, xytext=(x0 - 40, y), ha='right', va='center', fontsize=7, annotation_clip=False,
                    arrowprops=dict(arrowstyle='-', lw=0.5, color=INK, shrinkA=1, shrinkB=0))
    fig.text(0.0, 0.985, '(a)', fontsize=8, fontweight='bold', va='top')

    im = deck(15)                                             # 3549 x 1759
    ax = fig.add_axes([0.50, 0.10, 0.235, 0.80])
    ax.imshow(im[330:1739, 330:1960], interpolation='lanczos', aspect='equal')
    ax.axis('off')
    fig.text(0.495, 0.985, '(b)', fontsize=8, fontweight='bold', va='top')
    # traces: x ticks 0..1400 ns at 2418.5 + 144.8 per 200 ns; y ticks every 5 mm
    ax = fig.add_axes([0.80, 0.155, 0.195, 0.80])
    px = lambda t: 2418.5 + t * (3432.5 - 2418.5) / 1400.0
    py = Y_TRACE
    ty = (10.8, -11.4)
    tx = (-100, 1430)
    a, b = int(round(px(tx[0]))), int(round(px(tx[1])))
    c, d = int(round(py(ty[0]))), int(round(py(ty[1])))
    ax.imshow(im[c:d, a:b], extent=[tx[0], tx[1], ty[1], ty[0]], aspect='auto', interpolation='lanczos')
    ax.set_xlabel('time [ns]', labelpad=1.5)
    ax.set_ylabel('strip position [mm]', labelpad=0)
    ax.set_xticks([0, 500, 1000])
    fig.text(0.752, 0.985, '(c)', fontsize=8, fontweight='bold', va='top')
    save(fig, 'chamber')


def Y_TRACE(v):
    """pixel row of a strip position on the trace panel of slide 8 (ticks at 10 and -10 mm)"""
    return Y10 + (10 - v) * (YM10 - Y10) / 20.0


Y10, YM10 = 0.0, 1.0          # set in main() from the tick marks


def trace_ticks():
    """The five y tick marks of the trace panel: short dark runs left of the axis at x ~ 2331."""
    im = deck(15).astype(int)
    strip = im[60:1360, 2318:2330].sum(2).mean(1)
    rows = np.where(strip < 700)[0] + 60
    g = np.split(rows, np.where(np.diff(rows) > 1)[0] + 1)
    return [float(np.mean(x)) for x in g if len(x)]


# ---------------------------------------------------------------- one muon: slide 11
def fig_forward_fit():
    im = deck(20)
    style()
    fig = plt.figure(figsize=(W, 1.62))
    top, bot = 36, 289
    ext = [0, 1.92, 150.0 - (289 - 261.5) * 2.5 / 47.5, 150.0 + (261.5 - 36) * 2.5 / 47.5]
    spec = ((105, 417, 'data', 'magma', (0, 974)), (594, 906, 'model', 'magma', (0, 974)),
            (1082, 1410, 'data $-$ model', 'coolwarm', (-292, 292)))
    for k, (a, b, name, cmap, lim) in enumerate(spec):
        x = 0.078 + k * 0.318
        ax = fig.add_axes([x, 0.215, 0.215, 0.66])
        ax.imshow(im[top + 1:bot - 1, a + 2:b - 1], extent=ext, aspect='auto', interpolation='nearest')
        ax.set_title(name, pad=3)
        ax.set_xlabel('time [µs]', labelpad=1.5)
        ax.set_xticks([0, 0.5, 1, 1.5])
        ax.tick_params(color='white' if k < 2 else INK)
        if k == 0:
            ax.set_ylabel('strip position [mm]', labelpad=2)
        else:
            ax.set_yticklabels([])
        cax = fig.add_axes([x + 0.221, 0.215, 0.011, 0.66])
        cb = fig.colorbar(plt.cm.ScalarMappable(Normalize(*lim), cmap), cax=cax)
        cb.outline.set_linewidth(0.4)
        cb.ax.tick_params(labelsize=6.5, size=1.5, pad=1.5)
        if k == 2:
            cb.set_ticks([-200, 0, 200])
    save(fig, 'forward_fit')


# ---------------------------------------------------------------- performance: slides 13 and 14
def fig_performance():
    im = deck(27)
    style()
    fig = plt.figure(figsize=(W, 2.2))
    x_mm = lambda p: -200 + (p - 309.0) * 350.0 / (1040.0 - 309.0)
    y_mm = lambda p: 150 - (p - 134.5) * 350.0 / (864.5 - 134.5)
    a, b, c, d = 287, 1024, 65, 873
    ax = fig.add_axes([0.075, 0.15, 0.36, 0.82])
    ax.imshow(im[c:d, a:b], extent=[x_mm(a), x_mm(b), y_mm(d), y_mm(c)], interpolation='lanczos')
    ax.set_xlabel('$x$ [mm]', labelpad=1.5)
    ax.set_ylabel('$y$ [mm]', labelpad=0)
    cax = fig.add_axes([0.435, 0.15, 0.014, 0.82])
    cb = fig.colorbar(plt.cm.ScalarMappable(Normalize(0, 100), 'viridis'), cax=cax)
    cb.outline.set_linewidth(0.4)
    cb.set_label('efficiency [%]', labelpad=1)
    fig.text(0.0, 0.985, '(a)', fontsize=8, fontweight='bold', va='top')

    r = json.load(open(os.path.join(TALK, 'data', 'angle_resolution.json')))
    ax = fig.add_axes([0.615, 0.15, 0.375, 0.82])
    for pl, col, mk, name in (('x', BLUE, 'o', 'X view'), ('y', ORANGE, 's', 'Y view')):
        B = r['planes'][pl]['bins']
        m = np.array([(q['lo'] + q['hi']) / 2 for q in B])
        w = np.array([(q['hi'] - q['lo']) / 2 for q in B])
        ax.errorbar(m, [q['s68_deg'] for q in B], xerr=w, yerr=[q['s68_err_deg'] for q in B], fmt=mk, ms=3.5,
                    color=col, lw=0.9, label=f"{name}, all angles: {r['planes'][pl]['s68_deg']:.2f}°")
    ax.set_xlim(0, 18.5)
    ax.set_ylim(0, 2.0)
    ax.set_xlabel('|angle of the reference track| [°]', labelpad=1.5)
    ax.set_ylabel(r'angular resolution $\sigma_{68}$ [°]', labelpad=2)
    ax.legend(frameon=False, loc='lower left')
    ax.grid(alpha=0.25, lw=0.4)
    fig.text(0.53, 0.985, '(b)', fontsize=8, fontweight='bold', va='top')
    save(fig, 'performance')


# ---------------------------------------------------------------- gamma flash: replaces slides 20 and 21.6
def fig_flash():
    rows = [r for r in csv.DictReader(open(os.path.join(HERE, 'data', 'metrics_run_57_perdet.csv')))
            if r['cls'] == 'all']
    style()
    fig, ax = plt.subplots(figsize=(W * 0.62, 2.05))
    fig.subplots_adjust(left=0.14, right=0.985, bottom=0.15, top=0.98)
    ax.axhspan(3.0, 8.0, color=PURPLE, alpha=0.15, lw=0)
    ax.text(579, 4.9, 'thermal neutrons', color=PURPLE, ha='right', va='center', fontsize=7)
    ax.axhspan(0.45e-3, 4.5e-3, color=ORANGE, alpha=0.15, lw=0)
    ax.text(579, 1.42e-3, 'neutrons of 0.1 to 10 MeV', color=ORANGE, ha='right', va='center', fontsize=7)
    run = {'A': 540, 'B': 540, 'C': 525}
    for det, col, mk in (('A', BLUE, 'o'), ('B', MUTED, '^'), ('C', GREEN, 's')):
        p = sorted((float(r['resist']), float(r['recovery_ms'])) for r in rows if r['det'] == det)
        x, y = np.array(p).T
        ok = y < 24.0                                          # 24.9 ms = no recovery inside the 30 ms gate
        ax.plot(x[ok], y[ok], mk, ms=2.6, color=col, label=f'chamber {det}, DREAM', lw=0)
        yr = np.interp(run[det], x, y)
        ax.plot(run[det], yr, mk, ms=6.5, mfc='none', mec=INK, mew=0.9, zorder=6)
        print(f'   {det}: {yr:.2f} ms at {run[det]} V')
    ax.plot(540, 2.05e-3, '*', ms=8, color=RED, label='chamber A, direct digitizer', lw=0, zorder=7)
    ax.set_yscale('log')
    ax.set_ylim(2e-4, 60)
    ax.set_xlim(518, 581)
    ax.set_xlabel('voltage of the resistive strips [V]', labelpad=1.5)
    ax.set_ylabel(r'time after the $\gamma$ flash [ms]', labelpad=2)
    ax.legend(frameon=False, loc='center right', bbox_to_anchor=(1.0, 0.44), handletextpad=0.2, labelspacing=0.25)
    save(fig, 'flash_recovery')


# ---------------------------------------------------------------- imaging: slides 23.2 and 24
def read_hist2d(im):
    """Counts of the 92 x 84 histogram of slide 23.2, from its colours (log scale, 1 to 26).

    A bin with one track had the background colour on the slide, so it cannot be read back. The caption says so."""
    import plotstyle as PS
    cm = LinearSegmentedColormap.from_list('deck_density', [PS.SURFACE, '#e6dcea', '#c4a8cc', '#a06aa8', PS.ACCENT,
                                                            '#4a1f52'])
    nrm = LogNorm(1, 26)
    counts = np.arange(1, 27)
    pal = np.array([np.array(cm(nrm(k))[:3]) * 255 for k in counts])
    bg = im[60, 1300].astype(float)
    x0, x1, y0, y1 = 987.0, 2101.5, 47.5, 815.8               # axes box in pixels
    nx, ny = 92, 84
    H = np.zeros((nx, ny))
    hidden = 0
    for i in range(nx):
        for j in range(ny):
            cx = x0 + (i + 0.5) * (x1 - x0) / nx
            cy = y1 - (j + 0.5) * (y1 - y0) / ny
            blk = im[int(cy) - 3:int(cy) + 4, int(cx) - 4:int(cx) + 5].reshape(-1, 3).astype(float)
            # leave out the red dashed line drawn over the histogram
            keep = ~((blk[:, 0] > 200) & (blk[:, 1] < 200) & (blk[:, 0] - blk[:, 2] > 40))
            if keep.sum() < 6:
                hidden += 1
                H[i, j] = np.nan
                continue
            col = np.median(blk[keep], axis=0)
            if np.abs(col - bg).sum() < 22:
                continue
            dist = np.abs(pal - col).sum(1)
            if dist.min() < 14:
                H[i, j] = counts[dist.argmin()]
    # a bin fully under the line gets the mean of its neighbours
    for i, j in np.argwhere(np.isnan(H)):
        H[i, j] = np.nanmean(H[max(i - 1, 0):i + 2, max(j - 1, 0):j + 2])
    print(f'   2D histogram: {H.sum():.0f} tracks read back (slide: 8282, singles are invisible; scale ends at 26, '
          f'{hidden} bins under the line)')
    return H


def read_steps(im):
    """Counts of the two step histograms of slide 24."""
    x = lambda mm: 1233.5 + (mm + 150) * (2046.5 - 1233.5) / 300.0
    row0, row500 = 802.5, 129.5
    edges = np.linspace(-160, 160, 91)
    mid = 0.5 * (edges[1:] + edges[:-1])
    I = im.astype(int)
    out = {}
    for arm, rgb in (('A', (0, 114, 178)), ('C', (0, 158, 115))):
        mask = np.abs(I - np.array(rgb)).sum(2) < 60
        mask[:150, 1210:1490] = False                         # legend
        v = np.full(90, np.nan)
        for k, m in enumerate(mid):
            col = int(round(x(m)))
            rr = np.concatenate([np.where(mask[45:830, c])[0] + 45 for c in (col - 1, col, col + 1)])
            if len(rr):
                v[k] = (row0 - rr.mean()) * 500.0 / (row0 - row500)
        out[arm] = v
    out['A'] = np.where(np.isnan(out['A']), out['C'], out['A'])   # C is drawn over A: hidden means equal
    for arm, n in (('A', 8312), ('C', 7618)):
        print(f'   chamber {arm}: {np.nansum(out[arm]):.0f} tracks read back inside 160 mm (slide: {n} in total)')
    return edges, out


def fig_imaging():
    im = deck(56)
    H = read_hist2d(im)
    style()
    fig = plt.figure(figsize=(W, 1.98))
    ax = fig.add_axes([0.085, 0.17, 0.24, 0.76])
    cm = LinearSegmentedColormap.from_list('p', ['#eadff0', '#a06aa8', '#4a1f52'])
    ax.imshow(np.ma.masked_less(H.T, 0.5), origin='lower', extent=[-200, 200, -0.85, 0.85], aspect='auto', cmap=cm,
              norm=LogNorm(1, 26), interpolation='nearest')
    u = np.array([-200, 200])
    ax.plot(u, u / 235.2, '--', color=RED, lw=1.0)
    ax.text(-188, 0.74, r'$\tan\theta = u/L$', color=RED, fontsize=7.5, va='center')
    ax.set_xlim(-200, 200)
    ax.set_ylim(-0.85, 0.85)
    ax.set_xlabel('position on the strip plane $u$ [mm]', labelpad=1.5, x=0.46)
    ax.set_ylabel(r'reconstructed $\tan\theta$', labelpad=0)
    fig.text(0.0, 0.99, '(a)', fontsize=8, fontweight='bold', va='top')

    im = deck(57)
    ax = fig.add_axes([0.345, 0.05, 0.315, 0.88])
    x0, y0, s = 522.0, 463.0, 1.9482                           # capsule centre and pixels per mm (100 mm = 194.8 px)
    a, b, c, d = 47, 998, 92, 846
    ax.imshow(im[c:d, a:b], extent=[(a - x0) / s, (b - x0) / s, (y0 - d) / s, (y0 - c) / s], interpolation='lanczos')
    # the slide's own label sits on the tracks: a white box of the same size, with the new label in it
    ax.add_patch(Rectangle(((306 - x0) / s, (y0 - 328) / s), (740 - 306) / s, (328 - 278) / s, fc='white', ec='none',
                           zorder=11))
    ax.axis('off')
    ax.text(0, 82, '$^3$He capsule', ha='center', va='center', fontsize=7.5, zorder=12)
    ax.text(-216, 172, 'C', color=GREEN, fontsize=9, fontweight='bold', va='center')
    ax.text(216, 172, 'A', color=BLUE, fontsize=9, fontweight='bold', va='center', ha='right')
    ax.plot([-60, 40], [-183, -183], color=INK, lw=1.4, solid_capstyle='butt')
    ax.text(-10, -178, '100 mm', ha='center', va='bottom', fontsize=7,
            bbox=dict(fc='white', ec='none', alpha=0.8, pad=0.5))
    fig.text(0.34, 0.99, '(b)', fontsize=8, fontweight='bold', va='top')

    e, h = read_steps(im)
    ax = fig.add_axes([0.735, 0.17, 0.26, 0.76])
    ax.axvspan(-10, 10, color=RED, alpha=0.13, lw=0)
    for arm, col in (('A', BLUE), ('C', GREEN)):
        ax.stairs(h[arm], e, color=col, lw=0.9, label=f'chamber {arm}')
    ax.set_xlim(-100, 100)
    ax.set_ylim(0, 620)
    ax.set_xlabel('position at the target $x$ [mm]', labelpad=1.5, x=0.46)
    ax.set_ylabel('tracks / 3.6 mm', labelpad=1)
    ax.set_xticks([-50, 0, 50])
    ax.text(-93, 575, 'chamber A', color=BLUE, fontsize=7, va='center')
    ax.text(-93, 520, 'chamber C', color=GREEN, fontsize=7, va='center')
    fig.text(0.672, 0.99, '(c)', fontsize=8, fontweight='bold', va='top')
    save(fig, 'imaging')


FIGS = dict(setup=fig_setup, chamber=fig_chamber, forward_fit=fig_forward_fit, performance=fig_performance,
            flash=fig_flash, imaging=fig_imaging)

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', default='')
    a = ap.parse_args()
    t = trace_ticks()
    print('trace-panel ticks (rows):', [round(x) for x in t])
    if len(t) == 5:
        Y10, YM10 = t[0], t[4]
    for k, f in FIGS.items():
        if not a.only or k in a.only.split(','):
            f()
