#!/usr/bin/env python3
"""Stephan's CAD renders of the chambers, with labels.

chamber_cad      Paper I v5 Sec. 2.2: a chamber from outside (a) and cut open (b)
chamber_cad_tr   technical report Sec. 2.1: the HV connection (a, design of June 2025) and the four chambers at n_TOF (b)

Renders: from his email of 2026-12-16 ("mx cad picture.zip"), kept in
$WORK_DATA/x17_construction/cad_renders_2026-12-16 and on EOS mx17_construction/cad_renders_2026-12-16.
Label positions are in pixels of the original renders. The identification of the parts follows the chamber layout of
the paper (window, 5 mm gas gap, cathode, 30 mm drift gap, field cage, board, Rohacell, plate with an opening).

Usage: make_chamber_cad.py [folder with the renders]   -> out/chamber_cad.pdf, out/chamber_cad_tr.pdf (and .png)
"""
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
import paper_style as ps

SRC = Path(sys.argv[1] if len(sys.argv) > 1 else
           Path(os.environ.get('WORK_DATA', '/media/ucla/work')) / 'x17_construction/cad_renders_2026-12-16')

# file, crop (x0, y0, x1, y1), labels: (text, point x, y, text x, y, ha)
PANELS = [
    ('full mx.png', (0, 20, 1169, 500), [
        ('entrance window', 470, 170, 300, 45, 'center'),
        ('aluminum frame', 200, 280, 70, 430, 'center'),
        ('gas connection', 640, 366, 640, 478, 'center'),
        ('readout cards', 470, 408, 420, 478, 'center'),
        ('readout cards', 960, 232, 1010, 95, 'center'),
        ('readout board', 1040, 338, 1085, 440, 'center'),
    ]),
    ('semi mx.png', (0, 15, 1074, 350), [
        ('entrance window', 420, 130, 250, 40, 'center'),
        ('gas gap and cathode', 520, 198, 530, 335, 'center'),
        ('drift gap', 400, 245, 330, 335, 'center'),
        ('field cage', 832, 180, 745, 335, 'center'),
        ('readout card', 890, 170, 960, 80, 'center'),
        ('readout board', 190, 291, 75, 335, 'center'),
        ('plate', 880, 228, 960, 300, 'center'),
    ]),
]

PANELS_TR = [
    ("Capture d'écran 2025-06-20 144555.png", (40, 0, 900, 671), [
        ('HV box', 730, 95, 745, 24, 'center'),
        ('readout cards', 490, 75, 400, 24, 'center'),
        ('entrance window', 400, 330, 400, 400, 'center'),
        ('readout\nboard', 728, 440, 825, 470, 'center'),
        ('gas connection', 690, 553, 610, 645, 'center'),
    ]),
    ('4 mx.png', (130, 0, 920, 737), [
        ('readout cards', 750, 85, 820, 30, 'center'),
        ('entrance window', 600, 560, 520, 440, 'center'),
        ('target', 500, 330, 500, 330, 'center'),
    ]),
]


def draw(ax, f, crop, labels, tag):
    x0, y0, x1, y1 = crop
    im = np.asarray(Image.open(SRC / f).convert('RGB')).astype(float)
    bg = im[2, 2]                                           # the CAD background is a light gray-green: make it white
    im = np.where((np.abs(im - bg).max(2) < 6)[..., None], 255, im).astype(np.uint8)
    ax.imshow(im, interpolation='lanczos')
    ax.set_xlim(x0, x1)
    ax.set_ylim(y1, y0)
    ax.axis('off')
    ax.text(x0 + 4, y0 + 8, f'({tag})', weight='bold', va='top', fontsize=9, color=ps.INK)
    for t, px, py, tx, ty, ha in labels:
        ax.annotate(t, (px, py), (tx, ty), ha=ha, va='center', fontsize=7.5, color=ps.INK,
                    bbox=dict(boxstyle='square,pad=0.12', fc='white', ec='none'),
                    arrowprops=None if (px, py) == (tx, ty) else
                    dict(arrowstyle='-', lw=0.7, color=ps.INK, shrinkA=0, shrinkB=0))
        if (px, py) != (tx, ty):
            ax.plot(px, py, 'o', ms=2.6, mfc='white', mec=ps.INK, mew=0.7)


def save(fig, name):
    for ext, dpi in (('pdf', 300), ('png', 200)):
        fig.savefig(HERE / 'out' / f'{name}.{ext}', dpi=dpi)
    print(HERE / 'out' / f'{name}.pdf')


def main():
    ps.use()
    w = ps.FULL[0]
    hs = [(c[3] - c[1]) / (c[2] - c[0]) for _, c, _ in PANELS]
    fig, axs = plt.subplots(2, 1, figsize=(w, w * sum(hs) + 0.15), gridspec_kw=dict(height_ratios=hs))
    for ax, p, tag in zip(axs, PANELS, 'ab'):
        draw(ax, *p, tag)
    fig.subplots_adjust(0, 0, 1, 1, hspace=0.03)
    save(fig, 'chamber_cad')

    ws = [(c[2] - c[0]) / (c[3] - c[1]) for _, c, _ in PANELS_TR]
    fig, axs = plt.subplots(1, 2, figsize=(w, 0.98 * w / sum(ws)), gridspec_kw=dict(width_ratios=ws))
    for ax, p, tag in zip(axs, PANELS_TR, 'ab'):
        draw(ax, *p, tag)
    fig.subplots_adjust(0, 0, 1, 1, wspace=0.03)
    save(fig, 'chamber_cad_tr')


if __name__ == '__main__':
    main()
