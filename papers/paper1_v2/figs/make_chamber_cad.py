#!/usr/bin/env python3
"""A chamber from outside and cut open: Stephan's CAD renders of 2026-12-16 with labels (candidate for Paper I Sec. 2.2).

Renders: "full mx.png" and "semi mx.png" from his email of 2026-12-16 ("mx cad picture.zip"), kept in
$WORK_DATA/x17_construction/cad_renders_2026-12-16 and on EOS mx17_construction/cad_renders_2026-12-16.
Label positions are in pixels of the original renders. The identification of the parts follows the chamber layout of
the paper (window, 5 mm gas gap, cathode, 30 mm drift gap, field cage, board, Rohacell, plate with an opening).

Usage: make_chamber_cad.py [folder with the renders]   -> out/chamber_cad.pdf, .png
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


def main():
    ps.use()
    hs = [(c[3] - c[1]) / (c[2] - c[0]) for _, c, _ in PANELS]
    w = 5.3
    fig, axs = plt.subplots(2, 1, figsize=(w, w * sum(hs) + 0.15), gridspec_kw=dict(height_ratios=hs))
    for ax, (f, (x0, y0, x1, y1), labels), tag in zip(axs, PANELS, 'ab'):
        im = np.asarray(Image.open(SRC / f).convert('RGB')).astype(float)
        bg = im[2, 2]                                       # the CAD background is a light gray-green: make it white
        im = np.where((np.abs(im - bg).max(2) < 6)[..., None], 255, im).astype(np.uint8)
        ax.imshow(im, interpolation='lanczos')
        ax.set_xlim(x0, x1)
        ax.set_ylim(y1, y0)
        ax.axis('off')
        ax.text(x0 + 4, y0 + 8, f'({tag})', weight='bold', va='top', fontsize=9, color=ps.INK)
        for t, px, py, tx, ty, ha in labels:
            ax.annotate(t, (px, py), (tx, ty), ha=ha, va='center', fontsize=7.5, color=ps.INK,
                        bbox=dict(boxstyle='square,pad=0.12', fc='white', ec='none'),
                        arrowprops=dict(arrowstyle='-', lw=0.7, color=ps.INK, shrinkA=0, shrinkB=0))
            ax.plot(px, py, 'o', ms=2.6, mfc='white', mec=ps.INK, mew=0.7)
    fig.subplots_adjust(0, 0, 1, 1, hspace=0.03)
    out = HERE / 'out'
    fig.savefig(out / 'chamber_cad.pdf', dpi=300)
    fig.savefig(out / 'chamber_cad.png', dpi=200)
    print(out / 'chamber_cad.pdf')


if __name__ == '__main__':
    main()
