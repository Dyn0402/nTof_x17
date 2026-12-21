#!/usr/bin/env python3
"""Paper II, figure known_angle_geometry (section 7.1): a drawing of chamber E turned on the rotating stage at SPS.

A geometric diagram, not data. It replaces figures/known_angle_geometry.png, which was a zero-suppressed bar chart of
the Y-view kernel (lineage audit 2026-12-21, finding 12), not a drawing.

(a) Chamber E seen along the rotation axis of the stage (the x axis of the chamber, normal to the page). The beam is
    horizontal and the chamber normal is turned by the stage angle, 25.4 deg (the yaw measured from the alignment of
    the run; the stage was set to 25.64 deg). In this plane the beam crosses the drift gap at that angle, so the Y view
    (strips that measure y, seen here in cross-section) is the inclined view. The X view is not inclined. The track
    leaves a column of ionisation across the gap. Its electrons drift along the field, normal to the mesh, so the
    charge lands on the strips over a length g tan(theta).
(b) What the Y strips record: the landing position against the drift time. The charge from the mesh end arrives first
    and the charge from the cathode end arrives last. The landing position moves across the strips at the rate w (the
    slope the waveform fit returns). The column lasts T, the drift time across the whole gap.

No measured number is drawn except the stage angle. In particular the known-angle ratio is not on the figure: its
convention is decision D2 (papers/paper2/update_2026-12-21/ws3_known_angle/KNOWN_ANGLE_D2.md).

    .venv/bin/python papers/paper2/figs/make_known_angle_geometry.py
Writes papers/paper2/figs/out/known_angle_geometry.{pdf,png}.
"""
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Arc, FancyArrowPatch, Polygon, Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path[:0] = [os.path.join(REPO, 'papers'), REPO]
import paper_style as ps  # noqa: E402

OUT = os.path.join(HERE, 'out')
THETA_DEG = 25.4                 # stage angle (measured yaw); the only number on the figure
TH = np.radians(THETA_DEG)
G = 28.0                         # drift gap in drawing units (schematic: no value is quoted)
HALF_L = 34.0                    # half length of the drawn planes
C_MESH, C_CATH = '#D55E00', '#0072B2'          # mesh-end / cathode-end charge, as in forward_model
DEPTH = LinearSegmentedColormap.from_list('depth', [C_MESH, C_CATH])
INK, MUTED = ps.INK, ps.MUTED
FS = ps.BASE_PT


# Chamber frame: y along the planes (the coordinate the Y strips measure), z normal to them, mesh at z = 0, cathode at
# z = G. The track crosses the gap at TH to the normal, y(z) = (z - G/2) tan(TH). The display frame turns the chamber so
# that the track (the beam) is horizontal: the chamber normal then points at TH above the horizontal.
# (then mirrored top to bottom, so that the planes lean to the right and their labels read upwards).
ROT = -(np.pi / 2 - TH)
R = np.diag([1.0, -1.0]) @ np.array([[np.cos(ROT), -np.sin(ROT)], [np.sin(ROT), np.cos(ROT)]])
NORMAL = R @ np.array([0.0, 1.0])
ALONG = R @ np.array([1.0, 0.0])


def to_lab(y, z):
    return R @ np.array([y, z], dtype=float)


def plane(ax, z, **kw):
    a, b = to_lab(-HALF_L, z), to_lab(HALF_L, z)
    ax.plot([a[0], b[0]], [a[1], b[1]], **kw)


def chamber_panel(ax):
    ax.set_aspect('equal')
    ax.axis('off')
    ang_planes = np.degrees(np.arctan2(ALONG[1], ALONG[0]))

    # readout board with the Y strips in cross-section, the mesh, the cathode
    board = [to_lab(-HALF_L, -3.2), to_lab(HALF_L, -3.2), to_lab(HALF_L, -0.9), to_lab(-HALF_L, -0.9)]
    ax.add_patch(Polygon(board, closed=True, fc='#efe8d8', ec='#8c7b5a', lw=0.7, zorder=1))
    pitch = 2.6
    for yc in np.arange(-HALF_L + 1.6, HALF_L - 1.0, pitch):
        c = [to_lab(yc - 0.8, -0.9), to_lab(yc + 0.8, -0.9), to_lab(yc + 0.8, -0.35), to_lab(yc - 0.8, -0.35)]
        ax.add_patch(Polygon(c, closed=True, fc='#b87333', ec='none', zorder=2))
    plane(ax, 0.0, color=INK, lw=0.9, ls=(0, (2.5, 1.5)), zorder=3)
    plane(ax, G, color=INK, lw=2.0, zorder=3)
    # the side walls of the gas volume, faint
    for s in (-1, 1):
        a, b = to_lab(s * HALF_L, -0.9), to_lab(s * HALF_L, G)
        ax.plot([a[0], b[0]], [a[1], b[1]], color=ps.GRID, lw=1.0, zorder=0)

    # labels of the planes, written along the planes
    for (yy, zz, txt, va) in [(HALF_L - 1.0, G + 1.0, 'cathode', 'top'),
                              (HALF_L - 1.0, 1.0, 'mesh', 'top'),
                              (-HALF_L + 1.0, -4.0, 'Y strips', 'bottom')]:
        p = to_lab(yy, zz)
        ax.text(p[0], p[1], txt, rotation=ang_planes, rotation_mode='anchor', ha='right' if yy > 0 else 'left', va=va,
                fontsize=FS * 0.85, color=MUTED)

    # the beam, through the gap at mid-depth
    zmid = G / 2
    y_in, y_out = -G / 2 * np.tan(TH), G / 2 * np.tan(TH)          # track at the mesh and at the cathode
    p_mesh, p_cath = to_lab(y_in, 0.0), to_lab(y_out, G)
    x0, x1 = p_mesh[0] - 30, p_cath[0] + 26
    yb = p_mesh[1]
    ax.add_patch(FancyArrowPatch((x0, yb), (x1, yb), arrowstyle='-|>', mutation_scale=11, lw=1.1, color=INK,
                                 zorder=4))
    ax.text(x0, yb - 1.6, 'beam', ha='left', va='top', fontsize=FS, color=INK)

    # the charge column: ionisation along the track inside the gap, coloured by depth (mesh end orange)
    zs = np.linspace(0.4, G - 0.4, 15)
    for z in zs:
        q = to_lab((z - zmid) * np.tan(TH), z)
        ax.plot(q[0], q[1], 'o', ms=3.4, color=DEPTH(z / G), zorder=6, mec='none')
    # drift: electrons move along the field, normal to the mesh, and land below their point of creation
    for z in zs[::3]:
        y = (z - zmid) * np.tan(TH)
        a, b = to_lab(y, z - 0.9), to_lab(y, 0.5)
        if z > 2.0:
            ax.add_patch(FancyArrowPatch(tuple(a), tuple(b), arrowstyle='-|>', mutation_scale=7, lw=0.7,
                                         color=DEPTH(z / G), alpha=0.85, zorder=5))
    lab = to_lab(-HALF_L * 0.52, G * 0.6)
    ax.text(lab[0], lab[1], 'electrons drift\nnormal to the mesh', ha='center', va='center', fontsize=FS * 0.85,
            color=MUTED)

    # footprint on the strips: g tan(theta)
    a, b = to_lab(y_in, -5.2), to_lab(y_out, -5.2)
    ax.add_patch(FancyArrowPatch(tuple(a), tuple(b), arrowstyle='<->', mutation_scale=7, lw=0.8, color=INK, zorder=4))
    for yy in (y_in, y_out):
        t0, t1 = to_lab(yy, -4.4), to_lab(yy, -6.0)
        ax.plot([t0[0], t1[0]], [t0[1], t1[1]], color=INK, lw=0.6)
    m = to_lab(0.0, -6.6)
    ax.text(m[0], m[1], r'$g\,\tan\theta$', ha='right', va='center', fontsize=FS, color=INK)

    # drift gap g, along the normal at the right end
    yg = HALF_L + 3.0
    a, b = to_lab(yg, 0.0), to_lab(yg, G)
    ax.add_patch(FancyArrowPatch(tuple(a), tuple(b), arrowstyle='<->', mutation_scale=7, lw=0.8, color=INK))
    m = to_lab(yg + 1.4, G / 2)
    ax.text(m[0], m[1], 'drift gap $g$', ha='left', va='center', fontsize=FS, color=INK)

    # the chamber normal through the track's mid-point, and the stage angle between it and the beam
    c = to_lab(0.0, zmid)
    n0, n1 = c - NORMAL * 14, c + NORMAL * 24
    ax.plot([n0[0], n1[0]], [n0[1], n1[1]], color=MUTED, lw=0.7, ls=(0, (1, 1.5)), zorder=3)
    ax.text(n1[0] + 0.6, n1[1] - 0.4, 'chamber normal', ha='left', va='top', fontsize=FS * 0.85, color=MUTED)
    r_arc = 17.0
    ax.add_patch(Arc(tuple(c), 2 * r_arc, 2 * r_arc, theta1=-THETA_DEG, theta2=0, color=INK, lw=0.8, zorder=7))
    mid = np.radians(-THETA_DEG / 2)
    ax.text(c[0] + (r_arc + 1.2) * np.cos(mid), c[1] + (r_arc + 1.2) * np.sin(mid),
            r'$\theta = %.1f^\circ$' % THETA_DEG, ha='left', va='center', fontsize=FS, color=INK)

    # the stage axis (the chamber's x axis, normal to the page), at the middle of the gap
    ax.plot(c[0], c[1], marker='o', ms=6.5, mfc='white', mec=INK, mew=0.8, zorder=8)
    ax.plot(c[0], c[1], marker='.', ms=3.0, color=INK, zorder=9)
    s = to_lab(HALF_L * 0.55, zmid + 6.0)
    ax.annotate('stage axis', xy=tuple(c), xytext=tuple(s), fontsize=FS * 0.85, color=MUTED, ha='center',
                va='bottom', arrowprops=dict(arrowstyle='-', lw=0.5, color=MUTED, shrinkA=1, shrinkB=4))

    pts = np.array([to_lab(s * HALF_L, z) for s in (-1, 1) for z in (-7.5, G + 3)])
    ax.set_xlim(min(pts[:, 0].min(), x0) - 2, max(pts[:, 0].max(), x1) + 14)
    ax.set_ylim(pts[:, 1].min() - 2, pts[:, 1].max() + 3)
    ax.set_title('(a) Chamber E on the stage, seen along the stage axis', fontsize=FS, loc='left', color=INK)


def readout_panel(ax):
    T = 1.0
    span = G * np.tan(TH)
    t = np.linspace(0, T, 200)
    y = -span / 2 + span * t / T
    half_w = 1.6
    # the band of landed charge, coloured by the depth it came from
    for i in range(len(t) - 1):
        quad = [(t[i], y[i] - half_w), (t[i + 1], y[i + 1] - half_w), (t[i + 1], y[i + 1] + half_w),
                (t[i], y[i] + half_w)]
        ax.add_patch(Polygon(quad, closed=True, fc=DEPTH(t[i] / T), ec='none', alpha=0.55, zorder=2))
    ax.plot(t, y, color=INK, lw=0.9, zorder=3)
    # strips as faint rows, samples as faint columns
    pitch = 2.6
    for ys in np.arange(-span / 2 - 4, span / 2 + 5, pitch):
        ax.axhline(ys, color=ps.GRID, lw=0.5, zorder=0)
    for ts in np.arange(-0.2, 1.3, 0.1):
        ax.axvline(ts, color=ps.GRID, lw=0.5, zorder=0)
    ax.grid(False)

    # slope w
    ta, tb = 0.30, 0.58
    ya, yb = -span / 2 + span * ta, -span / 2 + span * tb
    ax.plot([ta, tb, tb], [ya, ya, yb], color=INK, lw=0.7, zorder=4)
    ax.text(tb + 0.03, (ya + yb) / 2, 'slope $w$', ha='left', va='center', fontsize=FS, color=INK)

    # duration T
    yT = -span / 2 - 4.2
    ax.add_patch(FancyArrowPatch((0, yT), (T, yT), arrowstyle='<->', mutation_scale=7, lw=0.8, color=INK))
    ax.text(T / 2, yT - 0.9, 'column duration $T$', ha='center', va='top', fontsize=FS, color=INK)
    for tt in (0, T):
        ax.plot([tt, tt], [yT - 0.6, -span / 2 + span * tt / T], color=MUTED, lw=0.5, ls=(0, (1, 1.5)))

    # extent g tan(theta)
    xs = T + 0.12
    ax.add_patch(FancyArrowPatch((xs, -span / 2), (xs, span / 2), arrowstyle='<->', mutation_scale=7, lw=0.8,
                                 color=INK))
    ax.text(xs + 0.03, 0, r'$g\,\tan\theta$', ha='left', va='center', fontsize=FS, color=INK)

    ax.text(0.16, -span / 2 - 0.4, 'mesh end first', ha='left', va='top', fontsize=FS * 0.85, color=C_MESH)
    ax.text(T - 0.16, span / 2 + 0.4, 'cathode end last', ha='right', va='bottom', fontsize=FS * 0.85,
            color=C_CATH)

    ax.set_xlim(-0.12, T + 0.42)
    ax.set_ylim(-span / 2 - 7.5, span / 2 + 3.5)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.set_xlabel('drift time', fontsize=FS, color=INK)
    ax.set_ylabel('landing position $y$ on the Y strips', fontsize=FS, color=INK)
    ax.set_title('(b) What the Y strips record', fontsize=FS, loc='left', color=INK)


def main():
    ps.use()
    fig = plt.figure(figsize=(6.1, 3.0), layout='constrained')
    gs = fig.add_gridspec(1, 2, width_ratios=[1.55, 1.0])
    chamber_panel(fig.add_subplot(gs[0]))
    readout_panel(fig.add_subplot(gs[1]))
    out = ps.save(fig, os.path.join(OUT, 'known_angle_geometry'))
    print(out)


if __name__ == '__main__':
    main()
