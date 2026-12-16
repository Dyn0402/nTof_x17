"""What the bulk-lab two-bar resistance probe reads on (a) a uniform sheet and (b) our resistive strips.

Probe (Stephan, 2026-12-16, three photos): two parallel bars of conductive fabric on foam, 40 mm long, "20 mm opening".
Scaled on the steel ruler in the photos: gap 18 mm, bars 40 mm long and 8 mm wide.
Strips (microscope photos, June 2026): 486 um wide on a 780 um pitch. The current can only flow along the strips, so the
bars lie across them. Writes probe_geometry.json next to this file. Run: .venv/bin/python <this file>
"""
import json
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

W, BAR, w, p = 40.0, 8.0, 0.486, 0.780     # mm
COV = w / p


def squares_uniform(gap, sheet_x, sheet_y, h=0.5):
    """R/rho_s between the bars on a uniform sheet sheet_x (along the bars) by sheet_y (along the current), in mm.
    Quarter model: by symmetry the line halfway between the bars is at V = 0 and the bar is at V = 1. Nodes sit at cell
    centres, so the free edges are insulating."""
    nx, ny = int(round(sheet_x / 2 / h)), int(round(sheet_y / 2 / h))
    x, y = (np.arange(nx) + .5) * h, (np.arange(ny) + .5) * h
    X, Y = np.meshgrid(x, y, indexing="ij")
    bar = (X < W / 2) & (Y > gap / 2) & (Y < gap / 2 + BAR)
    idx = np.arange(nx * ny).reshape(nx, ny)
    i = np.concatenate([idx[1:].ravel(), idx[:, 1:].ravel()])
    j = np.concatenate([idx[:-1].ravel(), idx[:, :-1].ravel()])
    G = coo_matrix((np.ones(i.size), (i, j)), shape=(nx * ny,) * 2)
    G = (G + G.T).tocsr()
    diag = np.asarray(G.sum(1)).ravel()
    diag[idx[:, 0]] += 2.0                  # half a cell to the V = 0 line
    free = ~bar.ravel()
    A = coo_matrix((diag, (np.arange(nx * ny),) * 2), shape=G.shape).tocsr() - G
    V = np.ones(nx * ny)
    V[free] = spsolve(A[free][:, free].tocsc(), -A[free][:, ~free] @ np.ones((~free).sum()))
    current = 2 * (2.0 * V[idx[:, 0]]).sum()   # both halves in x, per unit 1/rho_s; total voltage is 2
    return 2.0 / current


def squares_strips(gap):
    """R/rho_paste: W/p strips in parallel, each gap/w squares long."""
    return (gap / w) / (W / p)


out = dict(W=W, bar=BAR, strip=w, pitch=p, coverage=COV, uniform={}, strips={})
for gap in (18.0, 20.0):
    out["strips"][gap] = squares_strips(gap)
    s = {"cut to the probe": squares_uniform(gap, W, gap + 2 * BAR),
         "60x60": squares_uniform(gap, 60, 60), "100x100": squares_uniform(gap, 100, 100),
         "200x200": squares_uniform(gap, 200, 200), "400x400": squares_uniform(gap, 400, 400, 1.0)}
    out["uniform"][gap] = s
    print(f"gap {gap:.0f} mm: strips R = {squares_strips(gap):.3f} rho_paste;  uniform sheet R/rho_s:",
          {k: round(v, 3) for k, v in s.items()})
print("grid check, 100x100, gap 20, h 0.5 / 0.25:", squares_uniform(20., 100, 100), squares_uniform(20., 100, 100, .25))

# The paste values per board are in rhos_compare.py (the notebook holds direct multimeter readings).
Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=1))
