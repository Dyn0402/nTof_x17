#!/usr/bin/env python3
"""Checks parts/setup.json: overlaps between parts, masses per arm, and draws research/setup_check.png."""
import collections, json, math, sys
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation as Ro
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
H = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(H))
from materials import MAT
from build import volume
from shapely.geometry import Polygon as SP, box as sbox
P = json.loads((H / "parts/setup.json").read_text())
def verts(p):
    s = p["shape"]; t = np.linspace(0, 2 * np.pi, 25)[:-1]
    if s == "box": v = np.array([[x, y, z] for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)]) * p["size"]
    elif s == "prism": v = np.array([[x, y, z] for y in (0, p["h"]) for x, z in p["poly"]])
    else:
        r1, r2 = (p["r1"], p["r2"]) if s == "cone" else (p.get("r", p.get("r_out")),) * 2
        v = np.vstack([np.c_[r * np.cos(t), np.full(24, y * p["h"] / 2), r * np.sin(t)] for r, y in ((r1, -1), (r2, 1))])
    return Ro.from_euler("XYZ", p.get("rot", [0, 0, 0]), degrees=True).apply(v) + p["pos"]
V = {p["id"]: verts(p) for p in P}
# --- overlaps of bounding boxes (exact for boxes, all aligned with the axes); expected containers are skipped
bad = []
for i, p in enumerate(P):
    for q in P[i + 1:]:
        if p.get("date_to", "9") <= q.get("date_from", "0") or q.get("date_to", "9") <= p.get("date_from", "0"): continue
        a, b = V[p["id"]], V[q["id"]]
        d = np.minimum(a.max(0), b.max(0)) - np.maximum(a.min(0), b.min(0))
        if d.min() > 1 and "bracket" in p["id"] + q["id"]:         # L plates: use the true outline in x-z
            f = [SP(o["poly"]) if o["shape"] == "prism" and "rot" not in o else sbox(*V[o["id"]].min(0)[[0, 2]], *V[o["id"]].max(0)[[0, 2]]) for o in (p, q)]
            g = f[0].intersection(f[1])
            if g.buffer(-.5).is_empty: continue
            d = np.array([round(g.area), d[1], 9])
        if d.min() > 1: bad.append((p["id"], q["id"], d.round(1).tolist()))
fam = lambda s: s.split("_")[0]
print("overlaps > 1 mm between different objects:")
for a, b, d in bad:
    if a.startswith("capsule") and b.startswith("capsule"): continue   # nested cones
    if fam(a) != fam(b) or a[-1] != b[-1]: print("  ", a, b, d)
print("inside one object:", collections.Counter((a.rsplit("_", 1)[0], b.rsplit("_", 1)[0]) for a, b, d in bad if fam(a) == fam(b) and a[-1] == b[-1]))
# --- masses
def kg(p): return p["mass_kg"] if p.get("mass_kg") is not None else volume(p) / 1e6 * (p.get("density") or MAT[p["material"]][1])
T = collections.defaultdict(lambda: collections.defaultdict(float)); O = collections.defaultdict(lambda: collections.defaultdict(float))
for p in P:
    k = p["id"][-1] if p["id"][-2:] in ("_A", "_B", "_C", "_D") and not p["id"].startswith("frame_base") else "common"
    T[p["material"]][k] += kg(p); O[fam(p["id"]).rstrip("12")][k] += kg(p)
for t in (T, O):
    print("| | A | B | C | D | common | total |\n|---|---|---|---|---|---|---|")
    for n, c in sorted(t.items(), key=lambda q: -sum(q[1].values())): print(f"| {n} |" + "".join(f" {c.get(k, 0):.3g} |" for k in ("A", "B", "C", "D", "common")) + f" {sum(c.values()):.3g} |")
    print("| total |" + "".join(f" {sum(c.get(k, 0) for c in t.values()):.3g} |" for k in ("A", "B", "C", "D", "common")) + f" {sum(sum(c.values()) for c in t.values()):.3g} |")
# --- figure
col = dict(Al="#8a96a3", plastic_scint="#3d8fe0", liquid_scint="#e8b21c", carbon_fibre="#222", FR4="#2f9d5c", plastic="#555", PLA="#7a3b9d",
           SS="#c0392b", He3="#ff6a00", mylar="#bbb", gas_Ar="#cfe3ff", glass="#38b6c9", mixed="#c0392b")
fig, ax = plt.subplots(1, 3, figsize=(27, 11), gridspec_kw=dict(width_ratios=[1.05, .8, .8]))
def draw(ax, i, j, sel):
    for p in sorted((p for p in P if sel(p)), key=lambda p: V[p["id"]][:, 3 - i - j].max() * (-1 if (i, j) == (2, 1) else 1)):
        v = V[p["id"]][:, [i, j]]
        if p["id"].startswith("bracket") and (i, j) == (0, 2): o = np.array(p["poly"])
        else: o = v[ConvexHull(v, qhull_options="QJ").vertices]
        ax.add_patch(Polygon(o, fc=col.get(p["material"], "#999"), ec="k", lw=.35, alpha=.55))
    ax.set_aspect("equal"); ax.grid(alpha=.3)
draw(ax[0], 0, 2, lambda p: not p["id"].startswith("frame_"))
draw(ax[0], 0, 2, lambda p: p["id"].startswith("frame_post"))
ax[0].set(xlim=(-580, 580), ylim=(580, -580), xlabel="x (mm), north to the right", ylabel="z (mm), east downwards", title="Seen from above")
for a, xy in dict(A=(0, 560), B=(-560, 0), C=(0, -560), D=(560, 0)).items(): ax[0].text(*xy, a, fontsize=24, color="r", ha="center", va="center")
draw(ax[1], 0, 1, lambda p: p["id"][-2:] not in ("_A", "_C") or p["id"].startswith("frame"))
ax[1].set(xlim=(-900, 900), ylim=(-960, 560), xlabel="x (mm): arm B left, arm D right", ylabel="y (mm), beam up", title="From the east (arms A and C not drawn)")
draw(ax[2], 0, 1, lambda p: p["id"].endswith("_A") or p["id"].startswith("frame_post"))
ax[2].set(xlim=(-600, 600), ylim=(-560, 560), xlabel="x (mm)", ylabel="y (mm)", title="Arm A from outside (compare with photo 0717_090359234)")
fig.tight_layout(); fig.savefig(H / "research/setup_check.png", dpi=75)
