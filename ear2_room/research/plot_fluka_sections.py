#!/usr/bin/env python3
"""Check plots of parts/fluka.json: vertical and horizontal sections -> research/fluka_section_*.png"""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
H = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(H))
from materials import MAT
P = json.loads((H / "parts/fluka.json").read_text())


def poly_in(q, x, z):
    r = np.zeros(x.shape, bool)
    for a, b in zip(q, q[1:] + q[:1]):
        if a[1] != b[1]: r ^= ((a[1] > z) != (b[1] > z)) & (x < (b[0] - a[0]) * (z - a[1]) / (b[1] - a[1]) + a[0])
    return r


def inside(p, x, y, z):
    x, y, z = x - p["pos"][0], y - p["pos"][1], z - p["pos"][2]; r = np.hypot(x, z); s = p["shape"]
    if s == "prism":
        m = (y > 0) & (y < p["h"]) & poly_in(p["poly"], x, z)
        for h in p.get("holes", []): m &= ~poly_in(h, x, z)
        return m
    m, f = abs(y) < p["h"] / 2, y / p["h"] + .5
    if s == "cyl": return m & (r < p["r"])
    if s == "tube": return m & (r < p["r_out"]) & (r > p["r_in"])
    return m & (r < p["r1"] + (p["r2"] - p["r1"]) * f) & (r > p["r1_in"] + (p["r2_in"] - p["r1_in"]) * f)


def section(name, title, u, v, fun, labels, marks=(), n=1100, size=(11, 9)):
    U, V = np.meshgrid(np.linspace(*u, n), np.linspace(*v, n)); X, Y, Z = fun(U, V)
    img, used = np.ones(U.shape + (3,)), {}
    for p in P:
        i = inside(p, X, Y, Z)
        if i.any(): c = MAT[p["material"]]; img[i] = matplotlib.colors.to_rgb(c[3]); used[c[0]] = c[3]
    fig, ax = plt.subplots(figsize=size)
    ax.imshow(img, origin="lower", extent=[*u, *v], interpolation="nearest", aspect="equal")
    for kind, val, txt in marks:
        (ax.axhline if kind == "h" else ax.axvline)(val, color="#c0392b", lw=.8, ls="--")
        if kind == "h": ax.text(u[1], val, " " + txt, va="center", fontsize=8, color="#c0392b")
    ax.plot(0, 0, "+", color="#c0392b", ms=12); ax.set_xlabel(labels[0]); ax.set_ylabel(labels[1]); ax.set_title(title, loc="left", fontsize=11)
    ax.legend(handles=[Patch(fc=c, ec="k", lw=.4, label=l) for l, c in used.items()], loc="upper left", bbox_to_anchor=(1.14, 1), fontsize=8, frameon=False)
    fig.savefig(H / f"research/fluka_section_{name}.png", dpi=130, bbox_inches="tight"); plt.close(fig)


lev = [("h", -1100, "floor 18.40 m"), ("h", 4400, "ceiling 23.90 m"), ("h", 5180, "roof 24.68 m"), ("h", 0, "station 19.5 m")]
O = 1.0
section("vertical_ew", "Vertical section through the beam, seen from the south (east to the right)", (-6000, 6000), (-4500, 8000), lambda u, v: (O + 0 * u, v, u), ("z [mm], east", "y [mm]"), lev)
section("vertical_ns", "Vertical section 3.3 m east of the beam, through the door (north to the right)", (-16500, 5500), (-4500, 8000), lambda u, v: (u, v, 3300 + 0 * u), ("x [mm], north", "y [mm]"), lev, size=(14, 9))
section("horizontal", "Horizontal section at the station height (north up, east right)", (-3500, 5500), (-16500, 3500), lambda u, v: (v, 0 * u + O, u), ("z [mm], east", "x [mm], north"), size=(8, 14))
section("plug", "Floor plug and lower pipe (n_TOF's configuration, not ours)", (-600, 600), (-1700, -200), lambda u, v: (O + 0 * u, v, u), ("z [mm], east", "y [mm]"), [("h", -1100, "floor 18.40 m"), ("h", -1037.3, "plug top 18.463 m")], size=(9, 10))
