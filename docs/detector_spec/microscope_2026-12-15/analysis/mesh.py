"""Mesh period on every photo that shows the mesh, from the 2D Fourier transform.

The four strongest peaks between 15 and 120 um are refined (continuous DFT maximum). For each wire direction the
fundamental (~64 um) is kept, or twice a second harmonic (~32 um) where the fundamental is weak. Lengths along the
image y axis are divided by ASPECT (the y pixel is 0.6 % longer, see measure.py / circles.py). Writes mesh.csv.
"""
import csv
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import mlib

ASPECT = 1.006
CASES = [(16, "Nov 2025 test bulk B1, from above"), (17, "Nov 2025 test bulk B1, from below"),
         (69, "Jun 11, from above"), (71, "Jun 11, from below ('bot 670')"), (72, "Jun 11, from below"),
         (73, "Jun 18, under the mesh (1.97 um/px)"), (74, "Jun 18, imprint in a pillar left on the board")]
rows = []
for idx, note in CASES:
    img, px, meta = mlib.load(idx)
    found = {}
    for kx, ky, _ in mlib.fft_peaks(img, kmin=px / 120, kmax=px / 15, n=6):
        k = mlib.refine(img, (kx, ky))
        P, a = mlib.period(k, px)
        h = 2 if P < 45 else 1
        if not (55 < P * h < 70):
            continue
        a = a % 180
        # aspect correction: the length of k's direction stretches by sqrt(cos^2 + (ASPECT sin)^2)
        P = P * h / np.hypot(np.cos(np.radians(a)), ASPECT * np.sin(np.radians(a)))
        if not any(abs(((a - b + 90) % 180) - 90) < 15 for b in found):
            found[a] = P
    for a, P in sorted(found.items()):
        rows.append(dict(idx=idx, file=meta["file"], taken=meta["taken"].strftime("%Y-%m-%d"),
                         px_um=round(px, 3), direction_deg=round(a, 1), period_um=round(P, 2), note=note))
with open(mlib.OUT / "mesh.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for r in rows:
    print(f"#{r['idx']:02d} {r['taken']} {r['px_um']:.2f}  {r['direction_deg']:6.1f} deg  {r['period_um']:6.2f} um  {r['note']}")
