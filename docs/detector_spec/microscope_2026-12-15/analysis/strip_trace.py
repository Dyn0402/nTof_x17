"""Pitch and width of the resistive strips from traced strip contours, and the pads/vias in the same photo as ruler.

This replaces the strip part of measure.py. Nothing here is projected or averaged along the strips:
  1. Every strip foot (the place where the paste meets the polyimide or the copper) is traced row by row as a contour
     (minimum-cost path on the image gradient). The sign of the edge is fixed: the surface outside the strip is
     brighter than the flank of the strip, so a left foot is a falling edge and a right foot is a rising edge.
  2. All the contours of a photo are fitted with parallel, equally spaced lines. This gives pitch and width.
  3. The vias (centre of each 0.68 mm pad, 0.78 mm pitch in the Gerber) or the copper-free grid between the pads are
     located separately, in the gaps between strips, in the SAME photo. The ratio strip pitch / pad pitch needs no
     pixel size, and the position of the strips with respect to the pads can be followed from one gap to the next.
Photos on the copper HV bus have no pads under the strips: a strip pitch measured there cannot be a pad artefact.
"""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage, optimize

sys.path.insert(0, str(Path(__file__).parent))
import mlib

PAD = 780.0     # um, Gerber
Y_ASPECT = 1.006   # a pixel is 0.6 % longer along image y (bare pads and the Nov 2025 mesh, measure.py / mesh.py)
OBJ197 = 1.012     # the 1.97 um/px objective reads long: bare pads #10 788.2 +- 4.5 um, vias #64 790.4 +- 4 um, for 780


def scale(q):
    """um per pixel across the strips after calibration."""
    return q["px"] / (Y_ASPECT if q["tr"] else 1.0) / (OBJ197 if abs(q["px"] - 1.975) < 0.01 else 1.0)
# idx, label, transpose (strips run along image x), usable ranges along the strip (px), [(strip number, side, seed px)]
# side: 0 = left/top foot, 1 = right/bottom foot. Seeds are read by eye at the middle of the first range, +-12 px.
P = [
    (40, "20 Jan 2026, MX17 2", 0, [(0, 90), (170, 330), (400, 480)],
     [(0, 0, 112), (0, 1, 162), (1, 0, 290), (1, 1, 336), (2, 0, 459), (2, 1, 509)]),
    (45, "22 Jan 2026, pcb4", 1, [(0, 470)], [(0, 0, 121), (0, 1, 163), (1, 0, 294), (1, 1, 335)]),
    (49, "29 Apr 2026, mx4", 0, [(0, 480)], [(0, 0, 107), (0, 1, 180), (1, 0, 281), (1, 1, 353), (2, 0, 459), (2, 1, 528)]),
    (50, "29 Apr 2026, mx4", 0, [(0, 480)], [(0, 0, 127), (0, 1, 202), (1, 0, 299), (1, 1, 373), (2, 0, 472), (2, 1, 546)]),
    (52, "6 May 2026, over the pads", 0, [(0, 480)],
     [(0, 1, 64), (1, 0, 161), (1, 1, 235), (2, 0, 334), (2, 1, 407), (3, 0, 508), (3, 1, 579)]),
    (57, "6 May 2026, on the copper bus", 1, [(0, 270)], [(0, 0, 112), (0, 1, 175), (1, 0, 286), (1, 1, 350)]),
    (59, "10 Jun 2026, pcb1", 0, [(0, 480)],
     [(0, 1, 131), (1, 0, 203), (1, 1, 329), (2, 0, 402), (2, 1, 526), (3, 0, 600)]),
    (60, "10 Jun 2026, pcb1, on the copper bus", 0, [(10, 190)],
     [(0, 0, 52), (0, 1, 168), (1, 0, 250), (1, 1, 367), (2, 0, 447), (2, 1, 565)]),
    (601, "10 Jun 2026, pcb1, polyimide beside the bus", 0, [(350, 480)],
     [(0, 0, 47), (0, 1, 172), (1, 0, 245), (1, 1, 370), (2, 0, 443), (2, 1, 567)]),
    (61, "10 Jun 2026, pcb1, on the copper bus", 0, [(5, 150)], [(0, 1, 68), (1, 0, 222), (1, 1, 465), (2, 0, 622)]),
    (64, "10 Jun 2026, pcb1, before sanding", 0, [(0, 480)], [(0, 1, 71), (1, 0, 217), (1, 1, 470), (2, 0, 618)]),
    (66, "10 Jun 2026, pcb1, lightly sanded", 0, [(0, 480)], [(0, 1, 43), (1, 0, 187), (1, 1, 433), (2, 0, 585)]),
    (74, "18 Jun 2026, bulked board", 1, [(0, 170), (490, 640)],
     [(0, 1, 114), (1, 0, 188), (1, 1, 311), (2, 0, 388)]),
]


def trace(img, seed, side, ranges, px, half=14, span=12.0):
    """Contour of one foot: (rows, sub-pixel columns). Minimum-cost path, at most 1 px per row, inside +-half px of the
    straight line (free tilt up to 3 deg, offset up to 12 px) that collects the most gradient of the right sign."""
    s = ndimage.gaussian_filter(img, (1.5, 4.0 / px))
    g = np.gradient(s, axis=1) * (1 if side else -1)
    rows = np.concatenate([np.arange(*r) for r in ranges])
    r0 = np.mean(ranges[0])
    best = max(((np.mean(ndimage.map_coordinates(g, [rows, seed + o + t * (rows - r0)], order=1, mode="nearest")), o, t)
                for t in np.arange(-0.05, 0.0501, 0.0025) for o in np.arange(-span, span + .1, 1.0)))
    _, o, t = best
    out_r, out_c = [], []
    off = np.arange(-half, half + 1)
    for a, b in ranges:
        rr = np.arange(a, b)
        base = seed + o + t * (rr - r0)
        G = ndimage.map_coordinates(g, [np.repeat(rr, len(off)), (base[:, None] + off).ravel()], order=1,
                                    mode="constant", cval=-1e3).reshape(len(rr), -1)
        C = np.zeros_like(G)
        B = np.zeros(G.shape, int)
        C[0] = G[0]
        pen = 0.15 * np.std(G[G > -999])
        for i in range(1, len(rr)):
            prev = np.stack([np.r_[-np.inf, C[i - 1][:-1]] - pen, C[i - 1], np.r_[C[i - 1][1:], -np.inf] - pen])
            B[i] = prev.argmax(0) - 1
            C[i] = G[i] + prev.max(0)
        j = int(C[-1].argmax())
        path = [j]
        for i in range(len(rr) - 1, 0, -1):
            j += B[i][j]
            path.append(j)
        path = np.array(path[::-1])
        col = []
        for i, j in enumerate(path):
            d = 0.0
            if 0 < j < len(off) - 1:
                y0, y1, y2 = G[i, j - 1:j + 2]
                den = y0 - 2 * y1 + y2
                d = np.clip(0.5 * (y0 - y2) / den, -1, 1) if den < 0 else 0.0
            col.append(base[i] + off[j] + d)
        ok = (np.array(col) > 1) & (np.array(col) < img.shape[1] - 2)
        out_r.append(rr[ok])
        out_c.append(np.array(col)[ok])
    return np.concatenate(out_r), np.concatenate(out_c)


def comb(feet):
    """Parallel equally spaced lines: col = x0 + n*pitch + side*width + tilt*row. Returns the parameters (px) with
    errors from the scatter of the per-foot offsets (a strip edge is wavy, so the rows are not independent)."""
    tilt = np.mean([np.polyfit(r, c, 1)[0] for _, _, r, c in feet])
    n = np.array([f[0] for f in feet], float)
    s = np.array([f[1] for f in feet], float)
    b = np.array([np.median(c - tilt * (r - 240)) for _, _, r, c in feet])
    A = np.column_stack([np.ones_like(n), n, s])
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    res = b - A @ sol
    dof = max(len(b) - 3, 1)
    cov = np.linalg.inv(A.T @ A) * max((res ** 2).sum() / dof, 0.5 ** 2)
    return dict(x0=sol[0], pitch=sol[1], width=sol[2], epitch=cov[1, 1] ** .5, ewidth=cov[2, 2] ** .5, tilt=tilt,
                res=res, offs=b)


def disc(img, c0, r0, gap, px, rfix=None):
    """Least-squares fit of a soft-edged disc on a sloping background, using only pixels of the gap between two strips.

    gap: function row -> (first, last) usable column."""
    y0, x0 = c0
    ys, xs = np.mgrid[int(max(y0 - 1.9 * r0, 0)):int(min(y0 + 1.9 * r0, img.shape[0])),
                      int(max(x0 - 1.9 * r0, 0)):int(min(x0 + 1.9 * r0, img.shape[1]))]
    lo, hi = gap(ys)
    m = (xs > lo) & (xs < hi)
    s = ndimage.gaussian_filter(img, 2)[ys, xs]

    def model(p):
        r = np.hypot(ys - p[0], xs - p[1])
        return p[3] + p[4] * (ys - y0) / r0 + p[5] * (xs - x0) / r0 + p[6] / (1 + np.exp((r - p[2]) / p[7]))
    inside = np.hypot(ys - y0, xs - x0) < 0.7 * r0
    amp = np.median(s[m & inside]) - np.median(s[m & ~inside])
    f = optimize.least_squares(lambda p: (model(p) - s)[m], [y0, x0, r0, np.median(s[m]), 0, 0, amp, 4], loss="soft_l1",
                               f_scale=10, bounds=([y0 - r0, x0 - r0, .5 * r0, 0, -200, -200, -255, 1],
                                                   [y0 + r0, x0 + r0, 1.6 * r0, 300, 200, 200, 255, 25]))
    return f.x


def run(idx, label, tr, ranges, seeds):
    img, px, meta = mlib.load(idx if idx < 100 else idx // 10)
    im = img.T if tr else img
    kw = dict(half=5, span=4.0) if idx == 52 else {}   # there a pad border is only 15 px from a strip foot
    feet = [(n, s, *trace(im, c, s, ranges, px, **kw)) for n, s, c in seeds]
    q = comb(feet)
    q.update(idx=idx, label=label, tr=tr, px=px, meta=meta, im=im, feet=feet)
    return q


# Pad features in the same photos, in the coordinates of the (transposed) image. Vias: (column, row in pads, x, y), radius.
VIAS = {
    40: ([(0, 0, 212, 367), (1, 0, 410, 367)], 26),
    59: ([(0, 0, 160, 102), (1, 0, 362, 95), (2, 0, 558, 90), (0, 1, 163, 300), (1, 1, 363, 296), (2, 1, 560, 285)], 28),
    64: ([(0, 0, 147, 273), (1, 0, 548, 273)], 58),
    74: ([(0, 0, 155, 560), (1, 0, 353, 553)], 26),
}
# Borders of the copper-free grid between pads: (pad column, side, x). Side 1 = rising = the grid is on the right.
GRID = {52: ([(0, 0, 256), (1, 0, 452), (1, 1, 422), (2, 1, 620)], [(5, 155), (210, 355), (410, 475)])}
PITCH_STAGE = dict(a=60, b=61, n=15)   # two photos of the same print on the copper bus, 12.563 mm apart in stage X


def strip_gap(q, marg_um=8.0):
    """Function row -> usable columns of the gap that holds column x (the area between two strips)."""
    m = marg_um / q["px"]

    def g(x):
        n = np.floor((x - q["x0"]) / q["pitch"])

        def f(ys):
            t = q["tilt"] * (ys - 240)
            return q["x0"] + n * q["pitch"] + q["width"] + t + m, q["x0"] + (n + 1) * q["pitch"] + t - m
        return f
    return g


def pads(q):
    """Pad pitch across the strips (px) and the pad-centre positions (column number, x, y) measured in the same photo."""
    idx, im, px = q["idx"], q["im"], q["px"]
    if idx in VIAS:
        seeds, r = VIAS[idx]
        fit = [(c, w, *disc(im, (y, x), r, strip_gap(q)(x), px)[[1, 0, 2]]) for c, w, x, y in seeds]
        A = np.array([[1, 0, c, w] for c, w, *_ in fit] + [[0, 1, w, -c] for c, w, *_ in fit], float)
        # square lattice, rotated: x = x0 + c*a + w*b, y = y0 + w*a - c*b  (a, b = components of the pad vector)
        b = np.array([f[2] for f in fit] + [f[3] for f in fit])
        if len({f[1] for f in fit}) == 1:       # one row of vias: only their separation
            (x1, y1), (x2, y2) = fit[0][2:4], fit[-1][2:4]
            p, ep = np.hypot(x2 - x1, y2 - y1) / (fit[-1][0] - fit[0][0]), 1.5 * 2 ** .5
        else:
            X = np.array([[1, f[0], f[1]] for f in fit], float)   # across the strips only: free skew, no y scale used
            sol, *_ = np.linalg.lstsq(X, np.array([f[2] for f in fit]), rcond=None)
            res = np.array([f[2] for f in fit]) - X @ sol
            ysol, *_ = np.linalg.lstsq(X, np.array([f[3] for f in fit]), rcond=None)
            p = np.hypot(sol[1], ysol[1])
            ep = (max((res ** 2).sum() / (len(fit) - 3), .5 ** 2) * np.linalg.inv(X.T @ X)[1, 1]) ** .5
        return p, ep, [(f[0], f[2], f[3], f[4]) for f in fit]
    seeds, rng = GRID[idx]
    e = [(n, s, *trace(im, x, s, rng, px, half=6, span=5.0)) for n, s, x in seeds]
    g = comb(e)
    g["width"] = -g["width"]
    # e: side 0 = right border of grid line n, side 1 = left border; centre of pad n (between lines n and n + 1):
    cs = [(n, g["x0"] + n * g["pitch"] - g["width"] / 2 + g["pitch"] / 2, 240.0, np.nan) for n in (-1, 0, 1)]
    q["grid"] = dict(e=e, **g)
    return g["pitch"] * np.cos(np.arctan(g["tilt"])), g["epitch"], cs


def smooth_gaps(q):
    """The photo with the brushing texture smoothed inside the gaps only, so that the faint vias become visible."""
    im = q["im"]
    yy, xx = np.mgrid[:im.shape[0], :im.shape[1]]
    n = (xx - q["x0"] - q["tilt"] * (yy - 240)) / q["pitch"]
    f, wd, m = n - np.floor(n), q["width"] / q["pitch"], 4 / q["pitch"]
    gap = (f > wd + m) & (f < 1 - m)
    sg = (2.5, 6)
    s = ndimage.gaussian_filter(np.where(gap, im, 0.0), sg) / np.maximum(ndimage.gaussian_filter(gap * 1.0, sg), 1e-3)
    lo, hi = np.percentile(s[gap], [1, 99])
    a, b = np.percentile(im, [1, 99.5])
    return np.where(gap, np.clip((s - lo) / (hi - lo), 0, 1), 0.55 * np.clip((im - a) / (b - a), 0, 1))


def figure(Q):
    """Strips against pads in the same photo: May (strips drift over the pads) and June (a via in the middle of each gap)."""
    fig = plt.figure(figsize=(14.5, 8.6))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1], hspace=0.22, wspace=0.06, left=0.03, right=0.985, top=0.95, bottom=0.075)
    pan = [(52, gs[0, 0], "(a) 6 May 2026: pads visible, strips drift over them"),
           (59, gs[0, 1], "(b) 10 June 2026, pcb1: a pad via in the middle of every gap"),
           (64, gs[0, 2], "(c) 10 June 2026, pcb1, 1.97 µm/px: same"),
           (60, gs[1, 0], "(d) 10 June 2026: same strips on the bare copper bus, no pads")]
    for i, g, t in pan:
        q = Q[i]
        ax = fig.add_subplot(g)
        ax.imshow(smooth_gaps(q) if i in (59, 64) else q["im"], cmap="gray", aspect="equal",
                  **({} if i in (59, 64) else dict(vmin=np.percentile(q["im"], 1), vmax=np.percentile(q["im"], 99.5))))
        for n, s, r, c in q["feet"]:
            ax.plot(c, r, ".", ms=1.3, color="tab:red" if s else "deepskyblue")
        if i in VIAS:
            for c_, x, y, r in q["cs"]:
                th = np.linspace(0, 6.3, 100)
                ax.plot(x + r * np.cos(th), y + r * np.sin(th), color="gold", lw=1.5)
        if "grid" in q:
            for n, s, r, c in q["grid"]["e"]:
                for a, b in GRID[i][1]:
                    m = (r >= a) & (r < b)
                    ax.plot(c[m], r[m], color="gold", lw=1.5)
        L = 500 / q["px"]
        ax.plot([20, 20 + L], [462, 462], color="w", lw=4)
        ax.text(20 + L / 2, 450, "500 µm", color="w", ha="center", fontsize=9, weight="bold")
        ax.set_title(t, fontsize=10)
        ax.axis("off")
    ax = fig.add_subplot(gs[1, 1:])
    ax.set_position([0.42, 0.085, 0.56, 0.365])
    for i, c, mk, lab in ((40, "tab:blue", "s", "20 Jan, MX17 2"), (52, "tab:orange", "D", "6 May"),
                          (59, "tab:green", "o", "10 Jun, pcb1"), (64, "darkgreen", "^", "10 Jun, pcb1 (1.97 µm/px)"),
                          (74, "limegreen", "v", "18 Jun, bulked board")):
        o = np.array(Q[i]["off"])
        n = np.round(o[:, 0] - o[:, 0].min())
        ax.plot(n, o[:, 1], mk, color=c, ms=8, label=lab)
    nn = np.array([-0.3, 2.3])
    ax.plot(nn, 100 * nn + 112, "--", color="tab:orange", lw=1)
    ax.plot(nn, 100 * nn - 47, "--", color="tab:blue", lw=1)
    ax.text(1.45, 168, "dashed: 680 µm strips on 780 µm pads\n(+100 µm per gap)", fontsize=9, color="0.3")
    ax.axhline(0, color="tab:green", lw=1)
    ax.text(2.3, 6, "strip pitch = pad pitch", ha="right", va="bottom", color="tab:green", fontsize=9)
    ax.set_xticks([0, 1, 2]); ax.set_xlim(-0.3, 2.3)
    ax.set_xlabel("gap number in the photo"); ax.set_ylabel("pad centre − middle of gap (µm)")
    ax.set_title("(e) Position of the pads under the gaps, same photo, no assumption on where they should be", fontsize=10)
    ax.legend(fontsize=9, loc="upper left"); ax.grid(alpha=0.3)
    (mlib.OUT / "figures").mkdir(exist_ok=True)
    for e in ("png", "pdf"):
        fig.savefig(mlib.OUT / "figures" / f"fig_strips_vs_pads.{e}", dpi=150)
    plt.close(fig)


def main():
    (mlib.OUT / "trace").mkdir(parents=True, exist_ok=True)
    rows, Q = [], {}
    for c in P:
        q = run(*c)
        Q[q["idx"]] = q
        u, cos = q["px"], np.cos(np.arctan(q["tilt"]))
        p, w = q["pitch"] * cos, q["width"] * cos
        row = dict(idx=q["idx"] if q["idx"] < 100 else q["idx"] // 10, where=q["label"], file=q["meta"]["file"],
                   taken=q["meta"]["taken"].strftime("%Y-%m-%d %H:%M"), surface="copper bus" if "on the copper" in q["label"]
                   else "polyimide", pitch_cal_um=round(p * scale(q), 1), width_cal_um=round(w * scale(q), 1),
                   axis="y" if q["tr"] else "x", tag_px_um=round(u, 4), n_feet=len(q["feet"]),
                   pitch_um_tag=round(p * u, 1), pitch_err=round(q["epitch"] * u, 1), width_um_tag=round(w * u, 1),
                   width_err=round(q["ewidth"] * u, 1), pad_pitch_um_tag="", ratio="", ratio_err="", pitch_um="", width_um="",
                   offsets_um="")
        fig, ax = plt.subplots(figsize=(9, 9 * q["im"].shape[0] / q["im"].shape[1]))
        ax.imshow(q["im"], cmap="gray", vmin=np.percentile(q["im"], 1), vmax=np.percentile(q["im"], 99))
        for n, s, r, col in q["feet"]:
            ax.plot(col, r, ".", ms=1.2, color="tab:red" if s else "deepskyblue")
        if q["idx"] in VIAS or q["idx"] in GRID:
            pp, epp, cs = pads(q)
            q["cs"] = cs
            rat = p / pp
            er = rat * np.hypot(q["epitch"] / p, epp / pp)
            off = []
            for c_, x, y, r in cs:
                n = np.floor((x - q["x0"]) / q["pitch"]) if q["idx"] in VIAS else c_ + 1   # gap n is right of strip n
                mid = q["x0"] + n * q["pitch"] + (q["width"] + q["pitch"]) / 2 + q["tilt"] * (y - 240)
                off.append((x - mid) / pp * PAD)
                th = np.linspace(0, 6.3, 100)
                ax.plot(x + r * np.cos(th), y + r * np.sin(th), color="gold", lw=1)
                ax.plot(x, y, "+", color="gold")
            if "grid" in q:
                for n, s, r, col in q["grid"]["e"]:
                    ax.plot(col, r, ".", ms=1.2, color="gold")
            row.update(pad_pitch_um_tag=round(pp * u, 1), ratio=round(rat, 4), ratio_err=round(er, 4),
                       pitch_um=round(rat * PAD, 1), width_um=round(w / pp * PAD, 1),
                       offsets_um=" ".join(f"{o:+.0f}" for o in off))
            q["off"] = [((x - q["x0"]) / q["pitch"], o) for (c_, x, y, r), o in zip(cs, off)]
        rows.append(row)
        ax.set_title(f"#{row['idx']} {q['label']}", fontsize=9)
        ax.axis("off")
        fig.tight_layout(); fig.savefig(mlib.OUT / "trace" / f"t{q['idx']}.png", dpi=90); plt.close(fig)
        print(f"#{q['idx']:<3d} {q['label'][:42]:42s} {row['axis']} pitch {row['pitch_um_tag']:6.1f}±{row['pitch_err']:3.1f} "
              f"width {row['width_um_tag']:5.1f}±{row['width_err']:3.1f} res {np.round(q['res']*u,1)}"
              + (f"\n      pads {row['pad_pitch_um_tag']} (by the tag)  ratio {row['ratio']}±{row['ratio_err']} -> pitch {row['pitch_um']} "
                 f"width {row['width_um']}  pad centre - gap middle: {row['offsets_um']} um" if row["ratio"] else ""))
    r = np.array([[float(x["ratio"]), float(x["ratio_err"])] for x in rows if x["ratio"] and x["taken"][5:7] == "06"])
    wt = r[:, 1] ** -2
    print(f"June strip pitch / pad pitch: {(r[:, 0] * wt).sum() / wt.sum():.4f} ± {wt.sum() ** -.5:.4f}")
    r = np.array([[float(x["ratio"]), float(x["ratio_err"])] for x in rows if x["ratio"] and x["taken"][5:7] != "06"])
    wt = r[:, 1] ** -2
    print(f"Jan-May strip pitch / pad pitch: {(r[:, 0] * wt).sum() / wt.sum():.4f} ± {wt.sum() ** -.5:.4f}")
    for lab, f in (("June, polyimide", lambda x: x["taken"][5:7] == "06" and x["surface"] == "polyimide"),
                   ("June, copper bus", lambda x: x["taken"][5:7] == "06" and x["surface"] != "polyimide"),
                   ("January", lambda x: x["taken"][5:7] == "01"),
                   ("April-May, polyimide", lambda x: x["taken"][5:7] in ("04", "05") and x["surface"] == "polyimide")):
        z = np.array([[x["pitch_cal_um"], x["width_cal_um"]] for x in rows if f(x)])
        print(f"{lab:22s} n={len(z)}  pitch {z[:, 0].mean():.1f} (sd {z[:, 0].std(ddof=1):.1f})  width {z[:, 1].mean():.1f} "
              f"(sd {z[:, 1].std(ddof=1):.1f}, {z[:, 1].min():.0f}-{z[:, 1].max():.0f})")
    figure(Q)
    # ruler checks: the 1.97 um/px objective on bare pads (4 Sep 2025), the mesh printed in the pillar cap of #74
    img, px, _ = mlib.load(10)
    g = comb([(n, s_, *trace(img, x, s_, [(90, 380)], px)) for n, s_, x in [(0, 0, 196), (1, 0, 595), (0, 1, 130), (1, 1, 527)]])
    print(f"bare pads #10 (1.97 objective): pitch {g['pitch'] * px:.1f} ± {g['epitch'] * px:.1f} um by the tag, 780 expected")
    img, px, _ = mlib.load(74)
    c = img[150:330, 230:430]
    for lab, k0 in (("x", (1 / 16.2, 0)), ("y", (0, 1 / 16.2))):
        pk = [k for k in mlib.fft_peaks(c, 1 / 20, 1 / 12, 12) if abs(k[0] * k0[0] + k[1] * k0[1]) > 0.97 * np.hypot(*k[:2]) * np.hypot(*k0)]
        k = mlib.refine(c, pk[0][:2])
        print(f"mesh in the pillar of #74 along {lab}: {mlib.period(k, px)[0]:.2f} um by the tag, 63.5 expected")
    # absolute pitch from the stage: the strip centre in two photos, N pitches apart
    a, b = Q[PITCH_STAGE["a"]], Q[PITCH_STAGE["b"]]
    cen = lambda q, n: (q["meta"]["x_mm"] * 1000 + (q["x0"] + n * q["pitch"] + q["width"] / 2
                        + q["tilt"] * (80 - 240) - 320) * q["px"])
    d = cen(a, 0) - cen(b, 1)
    print(f"stage: strip centres {d:.1f} um apart; /14 {d/14:.1f}  /15 {d/15:.1f}  /16 {d/16:.1f}  /17 {d/17:.1f}")
    with open(mlib.OUT / "strip_trace.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


if __name__ == "__main__":
    main()
