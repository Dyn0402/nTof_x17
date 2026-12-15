"""Diameters of round features: bulk pillars (top and bottom), vias, the pillar remnant on the board.

For each feature: start from a centre and radius picked by eye, sample the photo along 180 radial lines, take on
each line the strongest gradient of the requested sign inside the radius window, and fit a circle to those edge
points (algebraic fit, then two rounds of 2.5-sigma clipping). The y pixel is 0.6 % longer than the x pixel
(measured on the pads and on the mesh), so y is scaled by ASPECT before the fit.

Writes analysis/circles.csv and analysis/circles/<case>.png.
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

ASPECT = 1.006  # y pixel / x pixel, from the pads (1.007) and the Nov 2025 mesh (1.005, 1.006)

# name, photo index, centre (x, y) px, radius window (r_min, r_max) px, edge sign (+1: brighter outside,
# -1: darker outside, 0: either), smoothing px, note
CASES = [
    ("pillar_top_nov", 16, (355, 268), (70, 110), 0, 2, "Nov 7 2025 test bulk B1, pillar seen from above through the mesh"),
    ("pillar_bot_nov", 17, (350, 240), (140, 215), 0, 3, "Nov 7 2025 B1, pillar from below (mesh peeled off), 1.97 um/px"),
    ("pillar_top_jun_a", 69, (350, 225), (100, 140), 0, 2, "Jun 11, pillar from above, outer dark ring"),
    ("pillar_top_jun_b", 70, (350, 222), (100, 140), 0, 2, "Jun 11 'top 940', outer dark ring"),
    ("pillar_topin_jun_a", 69, (350, 225), (75, 105), 0, 2, "Jun 11, pillar from above, inner light disk"),
    ("pillar_topin_jun_b", 70, (350, 222), (75, 105), 0, 2, "Jun 11 'top 940', inner light disk"),
    ("pillar_bot_jun_a", 71, (390, 282), (70, 110), 0, 2, "Jun 11 'bot 670', pillar from below, bright ring"),
    ("pillar_bot_jun_b", 72, (335, 265), (70, 110), 0, 2, "Jun 11, pillar from below, bright ring"),
    ("pillar_botout_jun_b", 72, (335, 265), (120, 175), 0, 2, "Jun 11, pillar from below, outer edge"),
    ("pillar_on_pcb_jun", 74, (330, 210), (100, 160), 0, 2, "Jun 18, pillar remnant left on the board"),
    ("via_hole", 6, (350, 270), (30, 60), 0, 1.5, "Sep 4 2025, MX17 2, open via in a pad"),
]


def fit_circle(x, y):
    A = np.column_stack([x, y, np.ones_like(x)])
    b = x ** 2 + y ** 2
    c, *_ = np.linalg.lstsq(A, b, rcond=None)
    xc, yc = c[0] / 2, c[1] / 2
    return xc, yc, np.sqrt(c[2] + xc ** 2 + yc ** 2)


def measure(name, idx, c0, rwin, sign, sm, note):
    img, px, meta = mlib.load(idx)
    img = ndimage.gaussian_filter(img, sm)
    th = np.linspace(0, 2 * np.pi, 180, endpoint=False)
    r = np.arange(rwin[0], rwin[1], 0.25)
    xc, yc = c0
    for _ in range(3):  # re-centre and repeat
        X, Y = [], []
        for t in th:
            xs, ys = xc + r * np.cos(t), yc + r * np.sin(t)
            ok = (xs > 1) & (xs < img.shape[1] - 2) & (ys > 1) & (ys < img.shape[0] - 2)
            if ok.sum() < 10:
                continue
            v = ndimage.map_coordinates(img, [ys[ok], xs[ok]], order=1)
            d = np.gradient(v)
            d = d * sign if sign else np.abs(d)
            j = int(np.argmax(d))
            X.append(xs[ok][j]); Y.append(ys[ok][j])
        X, Y = np.array(X), np.array(Y) * ASPECT
        keep = np.ones(len(X), bool)
        for _ in range(3):
            a, b, R = fit_circle(X[keep], Y[keep])
            res = np.hypot(X - a, Y - b) - R
            keep = np.abs(res) < 2.5 * np.std(res[keep]) + 1
        xc, yc = a, b / ASPECT
    D = 2 * R * px
    rms = np.std(res[keep]) * px
    row = dict(name=name, idx=idx, file=meta["file"], taken=meta["taken"].strftime("%Y-%m-%d %H:%M"),
               px_um=round(px, 3), diameter_um=round(D, 1), edge_rms_um=round(rms, 1), n_used=int(keep.sum()),
               n_lines=len(X), note=note)
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    ax.imshow(img, cmap="gray")
    ax.plot(X[keep], Y[keep] / ASPECT, ".", ms=2, color="tab:red")
    tt = np.linspace(0, 2 * np.pi, 200)
    ax.plot(xc + R * np.cos(tt), yc + R / ASPECT * np.sin(tt), "-", color="tab:cyan", lw=0.8)
    ax.set_title(f"#{idx} {meta['file']}\n{name}: diameter {D:.0f} um (edge rms {rms:.1f} um)", fontsize=8)
    ax.axis("off")
    fig.tight_layout()
    (mlib.OUT / "circles").mkdir(parents=True, exist_ok=True)
    fig.savefig(mlib.OUT / "circles" / f"{name}.png", dpi=100)
    plt.close(fig)
    return row


def main():
    rows = [measure(*c) for c in CASES]
    with open(mlib.OUT / "circles.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    for r in rows:
        print(f"{r['name']:20s} #{r['idx']:02d} {r['taken'][:10]}  D = {r['diameter_um']:6.1f} um  "
              f"(edge rms {r['edge_rms_um']}, {r['n_used']}/{r['n_lines']})  {r['note']}")


if __name__ == "__main__":
    main()
