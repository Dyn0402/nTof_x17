"""Measure the resistive-strip pitch and width, and the readout-pad pitch, on the Saclay microscope photos.

Method (one photo at a time):
  1. Rotate the photo so that the lines are vertical. The angle is the one that makes the profile across the lines
     sharpest (mlib.best_angle); it is fixed below so that the result is reproducible.
  2. Average the rotated photo along the lines (rows y0..y1 of the rotated crop, as fractions) to get the profile.
  3. Each edge was located by eye on the profile plots (diag.py) to about ±15 um. The code moves it to the largest
     |gradient| of the profile (smoothed with a 3 um Gaussian) within ±20 um of that point. For a resistive strip the
     edges are its two feet, where the paste meets the flat Kapton: the sharpest features of the profile. The width is
     therefore the width at the foot, flanks included. For pads the edges are those of the inter-pad gap, seen
     through the Kapton.
  4. Pitch: straight-line fit of edge position against period index, left and right edges with a common slope.
     The quoted error is the fit error (from the scatter of the edges), not a calibration error.

The microscope calibration (pixel size) is checked by the pads, whose pitch is 0.78 mm by design and by the Gerbers.

Writes analysis/measure.csv and analysis/measure/<case>.png.

The strip rows are superseded by strip_trace.py (2026-12-15): use this table for the bare pads only.
"""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).parent))
import mlib  # noqa: E402

# kind, photo index (time order), angle, (y0, y1) rows of the rotated crop, list of (left, right) edge pairs in um
# (None where the edge is outside the field), note
CASES = [
    # --- readout pads (calibration check); pairs are the inter-pad gaps
    ("pad", 0, -1.2, (0, 1), [(290, 410), (1070, 1190), (1855, 1965)], "Sep 4 2025, board mx17 1, bare pads, x"),
    ("pad", 0, 89.0, (0, 1), [(470, 585), (1260, 1370)], "Sep 4 2025, board mx17 1, bare pads, y"),
    ("pad", 7, 1.0, (0, 1), [(85, 225), (865, 1005), (1650, 1790)], "Sep 4 2025, board MX17 2, x"),
    ("pad", 7, 91.1, (0, 1), [(545, 685), (1335, 1465)], "Sep 4 2025, board MX17 2, y"),
    ("pad", 29, 93.4, (0, 1), [(45, 160), (830, 950), (1620, None)], "Jan 14, board mx17 7, y"),
    ("pad", 52, 89.7, (0, 1), [(580, 700), (1365, 1480)], "May 6, under the strips, y"),
    # --- resistive strips; pairs are the two feet of one strip
    ("strip", 40, 0.3, (0, 1), [(318, 520), (1005, 1205), (1690, 1893)], "Jan 20, MX17 2, narrow strips"),
    ("strip", 43, 89.6, (0, 1), [(75, 280), (770, 962), (1478, 1672)], "Jan 21, pcb 2, beaded strips"),
    ("strip", 44, 1.2, (0, 1), [(410, 590), (1085, 1270), (1770, 1960)], "Jan 22, pcb4, after sanding"),
    ("strip", 45, 88.9, (0, 0.75), [(365, 555), (1045, 1240)], "Jan 22, pcb4, strips into silver paste"),
    ("strip", 49, -0.7, (0, 1), [(300, 590), (980, 1270), (1690, 1965)], "Apr 29, mx4, sanded"),
    ("strip", 50, 0.6, (0, 1), [(380, 665), (1055, 1345), (1735, 2030)], "Apr 29, mx4, sanded"),
    ("strip", 51, -0.9, (0, 1), [(290, 575), (965, 1255), (1680, 1950)], "Apr 29, mx4, sanded"),
    ("strip", 52, -0.3, (0, 1), [(515, 800), (1195, 1490), (1880, 2170)], "May 6, strip 675/288"),
    ("strip", 53, 105.2, (0.45, 1), [(390, 680), (1075, 1365)], "May 6, joint 1, right-hand print"),
    ("strip", 57, 87.7, (0.55, 1), [(290, 590), (975, 1275), (1660, None)], "May 6, joint 5, right-hand print"),
    ("strip", 58, 88.2, (0.45, 1), [(145, 405), (830, 1100), (1510, None)], "May 6, joint 6, right-hand print"),
    ("strip", 59, -1.2, (0, 1), [(None, 385), (680, 1170), (1460, 1950), (2255, None)], "Jun 10, pcb1"),
    ("strip", 64, 1.0, (0, 1), [(None, 76), (372, 862)], "Jun 10, pcb1, before sanding (1.97 um/px)"),
    ("strip", 74, 90.5, (0, 1), [(None, 365), (655, 1160), (1450, None)], "Jun 18, beside a pillar"),
]


def refine_edge(g, x_um, px, win=20.0):
    i0 = int(round(x_um / px))
    w = int(round(win / px))
    lo, hi = max(i0 - w, 1), min(i0 + w, len(g) - 2)
    i = lo + int(np.argmax(np.abs(g[lo:hi + 1])))
    y0, y1, y2 = abs(g[i - 1]), abs(g[i]), abs(g[i + 1])
    den = y0 - 2 * y1 + y2
    off = 0.5 * (y0 - y2) / den if den != 0 else 0.0
    return (i + off) * px


def measure(kind, idx, ang, rows, pairs, note):
    img, px, meta = mlib.load(idx)
    _, rot = mlib.profile(img, ang, crop=0.9)
    h = rot.shape[0]
    prof = rot[int(rows[0] * h):int(rows[1] * h)].mean(axis=0)
    g = np.gradient(ndimage.gaussian_filter1d(prof, 3.0 / px))
    ref = [(refine_edge(g, a, px) if a is not None else None, refine_edge(g, b, px) if b is not None else None)
           for a, b in pairs]
    X, Y, T = [], [], []
    for n, (a, b) in enumerate(ref):
        if a is not None:
            X.append(n); Y.append(a); T.append(0)
        if b is not None:
            X.append(n); Y.append(b); T.append(1)
    A = np.column_stack([X, np.array(T) == 0, np.array(T) == 1]).astype(float)
    sol, *_ = np.linalg.lstsq(A, np.array(Y), rcond=None)
    dof = len(Y) - 3
    if dof > 0:
        s2 = ((np.array(Y) - A @ sol) ** 2).sum() / dof
    else:
        s2 = 2.0 ** 2  # no redundancy: assume 2 um per edge
    pitch, perr = sol[0], np.sqrt(s2 * np.linalg.inv(A.T @ A)[0, 0])
    widths = [b - a for a, b in ref if a is not None and b is not None]
    # for strips the pair is the strip; for pads the pair is the gap and the pad is pitch - gap
    w = float(np.mean(widths))
    wsd = float(np.std(widths, ddof=1)) if len(widths) > 1 else np.nan
    row = dict(kind=kind, idx=idx, file=meta["file"], taken=meta["taken"].strftime("%Y-%m-%d %H:%M"),
               px_um=round(px, 3), angle=ang, n_periods=len(pairs), pitch_um=round(pitch, 1),
               pitch_err_um=round(perr, 1), pair_width_um=round(w, 1),
               pair_width_sd=round(wsd, 1) if np.isfinite(wsd) else "",
               other_um=round(pitch - w, 1), edges_um=" ".join(f"{a and round(a)}-{b and round(b)}" for a, b in ref),
               note=note)
    fig, ax = plt.subplots(2, 1, figsize=(9, 5.5), sharex=True, gridspec_kw=dict(height_ratios=[2, 1]))
    x = np.arange(rot.shape[1]) * px
    ax[0].imshow(rot, cmap="gray", aspect="auto", extent=[0, x[-1], h * px, 0])
    ax[0].axhspan(rows[0] * h * px, rows[1] * h * px, color="yellow", alpha=0.06)
    ax[1].plot(x, prof, "k", lw=0.8)
    for a, b in ref:
        for e in (a, b):
            if e is not None:
                for axx in ax:
                    axx.axvline(e, color="tab:red", lw=0.7)
    lab = "strip (foot to foot)" if kind == "strip" else "inter-pad gap"
    ax[0].set_title(f"#{idx} {meta['file']}  ({row['taken']}, {px:.2f} um/px)\npitch {row['pitch_um']} ± "
                    f"{row['pitch_err_um']} um; {lab} {row['pair_width_um']} um", fontsize=8)
    ax[1].set_xlabel("position across the lines (um)")
    fig.tight_layout()
    (mlib.OUT / "measure").mkdir(parents=True, exist_ok=True)
    fig.savefig(mlib.OUT / "measure" / f"{kind}_{idx:02d}_{ang:+.0f}.png", dpi=100)
    plt.close(fig)
    return row


def main():
    rows = [measure(*c) for c in CASES]
    with open(mlib.OUT / "measure.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    for r in rows:
        other = "pad" if r["kind"] == "pad" else "gap"
        print(f"{r['kind']:5s} #{r['idx']:02d} {r['taken'][:10]} {r['px_um']:4.2f}  pitch {r['pitch_um']:6.1f} ± "
              f"{r['pitch_err_um']:4.1f}  {'strip' if r['kind'] == 'strip' else 'gap'} {r['pair_width_um']:6.1f} "
              f"(sd {r['pair_width_sd']})  {other} {r['other_um']:6.1f}   {r['note']}   [{r['edges_um']}]")


if __name__ == "__main__":
    main()
