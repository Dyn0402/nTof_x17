"""Candidate figures for the MX17 technical note from the Saclay microscope photos.

Every panel is the original photo (contrast stretched only), with a scale bar from the microscope's own pixel size
and the measured numbers from measure.csv / circles.csv written on it. Output: analysis/figures/*.png (and .pdf).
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
import strip_trace  # noqa: E402

FIG = mlib.OUT / "figures"
M = {(int(r["idx"]), r["kind"]): r for r in csv.DictReader(open(mlib.OUT / "measure.csv"))}
C = {r["name"]: r for r in csv.DictReader(open(mlib.OUT / "circles.csv"))}


def stretch(img, lo=0.5, hi=99.5):
    a, b = np.percentile(img, [lo, hi])
    return np.clip((img - a) / (b - a), 0, 1)


def show(ax, idx, title=None, bar_um=None, rot=0.0, crop=None, label=None):
    img, px, meta = mlib.load(idx)
    if rot:
        img = ndimage.rotate(img, rot, reshape=False, order=1, mode="nearest")
    if crop:
        y0, y1, x0, x1 = crop
        img = img[y0:y1, x0:x1]
    h, w = img.shape
    ax.imshow(stretch(img), cmap="gray", extent=[0, w * px, h * px, 0], interpolation="lanczos")
    ax.set_xticks([]); ax.set_yticks([])
    W, H = w * px, h * px
    if bar_um is None:
        bar_um = next(L for L in (1000, 500, 200, 100, 50, 20) if L < 0.3 * W)
    x0, y0 = W - bar_um - 0.04 * W, H - 0.06 * H
    ax.add_patch(plt.Rectangle((x0 - 0.015 * W, y0 - 0.075 * H), bar_um + 0.03 * W, 0.11 * H, color="black", alpha=0.6))
    ax.plot([x0, x0 + bar_um], [y0, y0], color="white", lw=3, solid_capstyle="butt")
    lab = f"{bar_um / 1000:g} mm" if bar_um >= 1000 else f"{bar_um} µm"
    ax.text(x0 + bar_um / 2, y0 - 0.025 * H, lab, color="white", ha="center", va="bottom", fontsize=8)
    if title:
        ax.set_title(title, fontsize=9)
    if label:
        ax.text(0.02 * W, 0.04 * H, label, color="white", fontsize=10, weight="bold", va="top",
                bbox=dict(facecolor="black", alpha=0.55, lw=0, pad=2))
    return px, W, H, meta


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png", dpi=150, bbox_inches="tight")
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


STRIP = {}
for _r in csv.DictReader(open(mlib.OUT / "strip_trace.csv")):
    STRIP.setdefault((int(_r["idx"]), _r["surface"]), _r)


def strip_text(idx):
    r = STRIP[(idx, "polyimide")]
    return f"pitch {float(r['pitch_cal_um']):.0f} µm, strip {float(r['width_cal_um']):.0f} µm"


def fig_evolution():
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.9))
    show(ax[0], 40, f"20 Jan 2026 (board MX17 2)\n{strip_text(40)}", bar_um=500, label="a")
    show(ax[1], 50, f"29 Apr 2026 (board mx4, sanded)\n{strip_text(50)}", bar_um=500, label="b")
    show(ax[2], 59, f"10 Jun 2026 (production board pcb1)\n{strip_text(59)}", bar_um=500, label="c")
    fig.suptitle("Resistive strips over the development: same 3.95 µm/px objective, same field (2.53 × 1.90 mm)",
                 fontsize=10)
    fig.tight_layout()
    save(fig, "fig_strip_evolution")


def fig_production():
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.3), gridspec_kw=dict(width_ratios=[1, 1]))
    px, W, H, _ = show(ax[0], 64, "10 Jun 2026, production board pcb1 (1.97 µm/px)", bar_um=200, label="a")
    q = strip_trace.run(*next(c for c in strip_trace.P if c[0] == 64))
    for n_, s_, rr, cc in q["feet"]:
        ax[0].plot(cc * px, rr * px, color="tab:orange", lw=0.8)   # the axes are in um
    y = 0.12 * H
    at = lambda n_, s_: float(np.interp(y, *next((rr * px, cc * px) for a_, b_, rr, cc in q["feet"] if (a_, b_) == (n_, s_))))
    e = [at(0, 1), at(1, 0), at(1, 1)]
    w = float(STRIP[(64, "polyimide")]["width_cal_um"])
    g = float(STRIP[(64, "polyimide")]["pitch_cal_um"]) - w
    off = 0
    for (a, b, t) in [(e[0] + off, e[1] + off, f"gap {g:.0f} µm"),
                      (e[1] + off, e[2] + off, f"strip {w:.0f} µm")]:
        ax[0].annotate("", (a, y), (b, y), arrowprops=dict(arrowstyle="<->", color="tab:orange"))
        ax[0].text((a + b) / 2, y - 0.02 * H, t, color="tab:orange", ha="center", va="bottom", fontsize=8,
                   bbox=dict(facecolor="black", alpha=0.5, lw=0, pad=1))
    ax[0].text(0.06 * W + off, 0.62 * H, "via\n(seen through\nthe Kapton)", color="white", fontsize=7)
    show(ax[1], 74, "18 Jun 2026, a bulk pillar left on the strips\nafter the mesh was removed (3.95 µm/px)",
         bar_um=500, label="b")
    fig.tight_layout()
    save(fig, "fig_production_strips")


def fig_junction():
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.9))
    show(ax[0], 56, "6 May 2026: strips at the HV contact\n(bright: probably the copper bus; right: Kapton)", bar_um=500, label="a")
    show(ax[1], 60, "10 Jun 2026: strips at the HV contact ('jonction HT')\n(top: probably the copper bus; bottom: Kapton)", bar_um=500, label="b")
    show(ax[2], 62, "10 Jun 2026: one gap at the bus edge\n(0.66 µm/px)", bar_um=100, label="c")
    fig.tight_layout()
    save(fig, "fig_hv_junction")


def fig_bulk():
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.9))
    show(ax[0], 70, f"11 Jun 2026: pillar seen from above\nthrough the mesh (outer ring "
                    f"{float(C['pillar_top_jun_b']['diameter_um']):.0f} µm, cap {float(C['pillar_topin_jun_b']['diameter_um']):.0f} µm)",
         bar_um=500, label="a")
    show(ax[1], 72, f"11 Jun 2026: pillar seen from below\n(bright rim {float(C['pillar_bot_jun_b']['diameter_um']):.0f} µm)",
         bar_um=500, label="b")
    px, W, H, _ = show(ax[2], 19, "7 Nov 2025 test bulk: a pillar cut through,\nthe mesh runs through it (1.97 µm/px)",
                       bar_um=200, label="c")
    fig.tight_layout()
    save(fig, "fig_bulk_pillars")


def fig_pads():
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.9))
    p = M[(7, "pad")]
    show(ax[0], 7, f"4 Sep 2025, bare board MX17 2: pads under the Kapton\npitch {float(p['pitch_um']):.0f} µm "
                   f"(design 780)", bar_um=500, label="a")
    show(ax[1], 29, "14 Jan 2026, board mx17 7: pads and their vias\n(bright dots) under the resistive layer",
         bar_um=500, label="b")
    fig.tight_layout()
    save(fig, "fig_readout_pads")


def fig_defects():
    fig, ax = plt.subplots(2, 3, figsize=(14, 7.4))
    show(ax[0, 0], 39, "20 Jan: strip breaking into drops", bar_um=500, label="a")
    show(ax[0, 1], 40, "20 Jan: partial strip breaks", bar_um=500, label="b")
    show(ax[0, 2], 42, "21 Jan: spark damage across three strips", bar_um=500, label="c")
    show(ax[1, 0], 41, "21 Jan: large resistive spot", bar_um=500, label="d")
    show(ax[1, 1], 45, "22 Jan: strips ending in silver paste (repair)", bar_um=500, label="e")
    show(ax[1, 2], 31, "14 Jan: possible spark marks ('spark_maybe')", bar_um=500, label="f")
    fig.tight_layout()
    save(fig, "fig_defects")


if __name__ == "__main__":
    fig_evolution(); fig_production(); fig_junction(); fig_bulk(); fig_pads(); fig_defects()
    print("figures in", FIG)
