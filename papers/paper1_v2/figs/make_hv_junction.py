"""The resistive strips at the copper HV bus: three of Stephan's microscope photos at the printed size of the
technical report (full width, three panels). Paper version of fig_hv_junction from
docs/detector_spec/microscope_2026-12-15/analysis/make_figures.py, which picked the photos by their index in a list
sorted by file time; here they are named.

Photos: $X17_CONSTRUCTION (the microscope_2026-12-15 folder), else $WORK_DATA/x17_construction/microscope_2026-12-15,
else the laptop copy. Master copy on EOS:
/eos/experiment/ntof/data/x17/mx17_construction/microscope_2026-12-15/ (SHA256SUMS.txt lists the photos).
Output: out/hv_junction.{pdf,png}.

Each panel is the photo with its contrast stretched (0.5-99.5 percentile) and nothing else changed. The scale bar uses
the pixel size the microscope wrote in the TIFF (tag 42012, mm per pixel).
"""
import os
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]
import paper_style as ps                 # noqa: E402

OUT = HERE / 'out'
CANDIDATES = [os.environ.get('X17_CONSTRUCTION'),
              os.environ.get('WORK_DATA') and os.path.join(os.environ['WORK_DATA'],
                                                           'x17_construction/microscope_2026-12-15'),
              '/media/dylan/data/x17/mx17_construction/microscope_2026-12-15']
ROOT = next(Path(c) for c in CANDIDATES if c and Path(c).is_dir())
SRC = ROOT / 'image mx17 mitu 1226'

# (file, scale bar in um, labels as (text, x, y) in axes fraction): which side is the bus and which the polyimide.
# The bright, smooth region is taken to be the Ni/Au-finished copper bus (FINDINGS.md section 5, to confirm with
# Stephan); in (a) the bus is on the left, in (b) and (c) at the top.
PANELS = [
    ('mx17 05 mai/piste rac4.tif', 500, [('bus', 0.06, 0.90), ('polyimide', 0.97, 0.90)]),
    ('prod 10 juin/pcb1/jonction ht.tif', 500, [('bus', 0.50, 0.93), ('polyimide', 0.50, 0.26)]),
    ('prod 10 juin/pcb1/jonction ht 3.tif', 100, [('bus', 0.50, 0.93), ('polyimide', 0.50, 0.26)]),
]


def load(rel):
    im = Image.open(SRC / rel)
    px_um = im.tag_v2.get(42012) * 1000.0
    img = np.asarray(im.convert('L'), dtype=float)
    lo, hi = np.percentile(img, [0.5, 99.5])
    return np.clip((img - lo) / (hi - lo), 0, 1), px_um


def box(ax, x, y, text, ha='center', va='center', size=None):
    ax.text(x, y, text, transform=ax.transAxes, ha=ha, va=va, color='white', fontsize=size or ps.BASE_PT - 1,
            bbox=dict(facecolor='black', alpha=0.55, lw=0, pad=1.5))


def main():
    ps.use()
    fig, axs = ps.fig_for('full', height=1.75, ncols=3)
    for ax, letter, (rel, bar_um, labels) in zip(axs, 'abc', PANELS):
        img, px = load(rel)
        h, w = img.shape
        W, H = w * px, h * px
        ax.imshow(img, cmap='gray', extent=[0, W, H, 0], interpolation='lanczos')
        ax.set_xticks([]); ax.set_yticks([])
        x1, y0 = 0.96 * W, 0.91 * H                       # scale bar, lower right
        ax.add_patch(plt.Rectangle((x1 - bar_um - 0.03 * W, y0 - 0.13 * H), bar_um + 0.06 * W, 0.19 * H,
                                   color='black', alpha=0.55, lw=0))
        ax.plot([x1 - bar_um, x1], [y0, y0], color='white', lw=2, solid_capstyle='butt')
        ax.text(x1 - bar_um / 2, y0 - 0.03 * H, f'{bar_um} µm', color='white', ha='center', va='bottom',
                fontsize=ps.BASE_PT - 1)
        box(ax, 0.03, 0.06 if letter != 'a' else 0.06, f'({letter})', ha='left', size=ps.BASE_PT)
        for text, x, y in labels:
            ha = 'left' if x < 0.2 else 'right' if x > 0.8 else 'center'
            box(ax, x, y, text, ha=ha)
    # (a) panel label would sit on the bright bus: keep it, the dark box makes it readable.
    OUT.mkdir(exist_ok=True)
    for ext in ('pdf', 'png'):
        fig.savefig(OUT / f'hv_junction.{ext}', dpi=300, bbox_inches='tight', pad_inches=0.01)
    print('photos from', ROOT)
    print('wrote', OUT / 'hv_junction.pdf')


if __name__ == '__main__':
    main()
