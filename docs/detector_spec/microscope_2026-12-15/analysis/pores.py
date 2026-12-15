"""Pinholes ("pores") in the plain resistive layers (Oct 2025 - Jan 2026 test boards).

Dark, compact blobs below (local background - 5 x robust sigma), larger than 2 px across, on a flattened image
(background = 80 um median filter). Reports the pore density and the equivalent-diameter distribution.
"""
import sys
from pathlib import Path
import numpy as np
from scipy import ndimage
sys.path.insert(0, str(Path(__file__).parent))
import mlib

CASES = [(12, "Oct 23 2025, brushed with foam (Makita)"), (13, "Oct 23 2025, brush k1"),
         (15, "Oct 23 2025, mx2 before brushing"), (21, "Jan 13 2026, test 'depart -10Y'"),
         (24, "Jan 13 2026, test 'depart -10Y-10X'")]

for idx, note in CASES:
    img, px, meta = mlib.load(idx)
    bg = ndimage.median_filter(img, size=max(5, int(80 / px)))
    r = img - bg
    s = 1.4826 * np.median(np.abs(r - np.median(r)))
    m = r < -5 * s
    lab, n = ndimage.label(m)
    sizes = ndimage.sum(m, lab, range(1, n + 1))
    d = 2 * np.sqrt(sizes / np.pi) * px
    keep = d > 2.5 * px
    d = d[keep]
    area = img.size * px * px * 1e-6  # mm2
    q = np.percentile(d, [50, 90, 99]) if len(d) else [0, 0, 0]
    print(f"#{idx:02d} {meta['taken']:%Y-%m-%d} {px:.2f} um/px  {len(d)} pores in {area:.2f} mm2 = "
          f"{len(d) / area:.0f}/mm2; > 20 um: {(d > 20).sum() / area:.1f}/mm2; D50/90/99 = "
          f"{q[0]:.0f}/{q[1]:.0f}/{q[2]:.0f} um, max {d.max():.0f} um; area fraction {(sizes[keep].sum() * px * px * 1e-6) / area * 100:.2f} %  {note}")
