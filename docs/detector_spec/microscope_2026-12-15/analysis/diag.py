"""Diagnostic plots: rotated photo, profile across the strips and |gradient|, fine x grid, for choosing edges by eye."""
import sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage
sys.path.insert(0, str(Path(__file__).parent))
import mlib

def diag(idx, ang, crop=0.9, out=None, smooth=3.0):
    img, px, meta = mlib.load(idx)
    prof, rot = mlib.profile(img, ang, crop=crop)
    s = ndimage.gaussian_filter1d(prof, smooth / px)
    g = np.gradient(s) / px
    x = np.arange(len(prof)) * px
    fig, ax = plt.subplots(3, 1, figsize=(16, 9), sharex=True, gridspec_kw=dict(height_ratios=[2, 1, 1]))
    ax[0].imshow(rot, cmap="gray", aspect="auto", extent=[0, x[-1], rot.shape[0] * px, 0])
    ax[1].plot(x, prof, "k", lw=0.8)
    ax[2].plot(x, g, "k", lw=0.8)
    for a in ax[1:]:
        a.set_xticks(np.arange(0, x[-1], 100)); a.set_xticks(np.arange(0, x[-1], 20), minor=True)
        a.grid(which="major", alpha=0.6); a.grid(which="minor", alpha=0.2)
    ax[0].set_title(f"#{idx} {meta['file']}  angle {ang:.2f}", fontsize=9)
    fig.tight_layout(); fig.savefig(out or str(mlib.OUT / "diag" / f"d{idx:02d}_{ang:+.0f}.png"), dpi=70); plt.close(fig)

if __name__ == "__main__":

    (mlib.OUT / "diag").mkdir(parents=True, exist_ok=True)
    for a in sys.argv[1:]:
        i, _, an = a.partition(":")
        diag(int(i), float(an))  # argument: index:angle
