#!/usr/bin/env python3
"""cap_stack.py -- capacitances inside the MX17 readout board (3498-A), old and production stack-ups.

A 3D finite-difference Laplace solve of a periodic patch of the pad matrix, from the mesh down to the back of the
board. It returns the Maxwell capacitance matrix of every conductor in the patch (the readout combs and, if asked,
the resistive strips), scaled to one full readout strip (256 pads, 399.36 mm).

It is the successor of papers/paper2/hits_daq/coupling/physics/cap3d.py (2026-11-09), which made the numbers of
"Capacitive coupling in strip microTPCs/mechanism_and_scaling.md". The solver core is the same 7-point scheme.
What is new:
  * any layer list (thickness, permittivity) and copper of finite thickness;
  * the copper of the gerbers: pads on L4, a 0.25 mm via barrel from L4 to L7 under every pad, a 0.5 mm land on
    L5 and on L6 around every via, the 0.10 x 0.39 mm stub to the bus on the layer of the pad's view, the 0.098 mm
    bus, and a 0.65 mm land on L7 (papers/paper1_v2/figs/render3d/mx17-readout-stack-3d.html, PATCH);
  * the gerber assignment of the views: column combs (bus along y, stub +x) on L5, row combs (bus along x,
    stub -y) on L6, checkerboard (col+row even -> L5);
  * an n x n pad supercell, so that a comb's first and second neighbours are separate conductors;
  * --legacy reproduces cap3d.py exactly (same masks, same grid), as the like-for-like check.

Usage:  python cap_stack.py <case> [<case> ...] --out results.json      (see CASES below; "all" runs every case)
"""
import argparse, json, sys, time
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sl

EPS0 = 8.8541878128e-12
PITCH = 0.78e-3          # pad pitch (m)
PAD = 0.68e-3            # pad side
DOT_R = 0.25e-3          # L5 / L6 via land radius (0.5 mm)
L7_R = 0.325e-3          # L7 land radius (0.65 mm)
VIA_R = 0.125e-3         # plated hole radius (0.25 mm drill); a hollow barrel is a conductor surface, solid here
BUS_W = 0.098e-3
STUB_W = 0.100e-3
ESL_W = 0.486e-3         # resistive strip width on the 0.78 mm pad pitch, gaps over the pad centres (ledger §2, locked
                         # 2026-12-16). Runs keyed without '_eslw...' (2026-12-14) used 0.55 mm on a patch pitch of 0.78
                         # (then thought to be 0.80); --esl-w 550 reproduces them
PADS_PER_STRIP = 256     # every second pad of a 512-pad row (or column)
STRIP_LEN = 512 * PITCH  # 399.36 mm


# ----------------------------------------------------------------------------------------------- stacks
def stack_old(fr4=264e-6, ins=70.5e-6, er_ins=3.4, er_fr4=4.4):
    """cap3d.py's stack: zero-thickness copper, mesh / 150 um gas / ESL / insulator / L4 / 3 x FR4 / L7."""
    return [("gas", 150e-6, 1.0, 8, None), ("ESL", 0, None, 0, None),
            ("ins", ins, er_ins, 5, None), ("L4", 0, None, 0, None),
            ("d45", fr4, er_fr4, 6, None), ("L5", 0, None, 0, None),
            ("d56", fr4, er_fr4, 6, None), ("L6", 0, None, 0, None),
            ("d67", fr4, er_fr4, 6, None), ("L7", 0, None, 0, None)]


def stack_prod(eps=(4.1, 3.5, 3.35), t528=28e-6, cu=True, back="rohacell", esl_t=10e-6):
    """Production stack-up (B. Mehl, 2026-12-14), mesh side first.  eps = (EM-370, EM-528, Upilex).
    t528 = EM-528 left over the pad tops (28 um, or 20.8 um if the resin fills the pad gaps).
    The gaps between copper features are filled with the prepreg that flows into them (EM-528 on L4 and L7,
    EM-370 on L5 and L6).  back: 'rohacell' = 5 mm of Rohacell (eps 1.07) to the grounded aluminium,
    'neumann' = 2 mm of air and no ground, 'ground' = a ground plane against the back face (extreme)."""
    e370, e528, eupi = eps
    c4, c56, c7 = (30e-6, 17e-6, 30e-6) if cu else (0, 0, 0)
    L = [("gas", 150e-6, 1.0, 8, None)]
    L += [("ESL", esl_t, 1.0, 1 if esl_t else 0, None)]
    L += [("upi1", 25e-6, eupi, 3, None), ("p528a", t528, e528, 3, None),
          ("L4", c4, e528, 2 if c4 else 0, None),
          ("d45", 100e-6, e370, 6, None),
          ("L5", c56, e370, 1 if c56 else 0, None),
          ("d56", 100e-6, e370, 6, None),
          ("L6", c56, e370, 1 if c56 else 0, None),
          ("d67", 100e-6, e370, 6, None),
          ("L7", c7, e528, 2 if c7 else 0, None),
          ("p528b", 28e-6, e528, 2, None), ("upi2", 25e-6, eupi, 2, None)]
    if back == "rohacell":
        L += [("roha", 5e-3, 1.07, 10, "geom")]
    elif back == "neumann":
        L += [("air", 2e-3, 1.0, 10, "geom")]
    return L


def zgrid(layers):
    """Planes (z of each), permittivity per interval, and the plane range [first, last] of every layer."""
    z = [0.0]; er = []; rng = {}
    for name, t, e, n, mode in layers:
        k0 = len(z) - 1
        if t > 0:
            if mode == "geom":     # first interval ~25 um, growing
                w = np.geomspace(1, 25, n); w = w / w.sum() * t
            else:
                w = np.full(n, t / n)
            for dz in w:
                z.append(z[-1] + dz); er.append(e)
        rng[name] = (k0, len(z) - 1)
    return np.array(z), np.array(er), rng


# ------------------------------------------------------------------------------------------- rasterising
def frac1d(xc, dx, a, b):
    """Fraction of each node's control volume [x - dx/2, x + dx/2] inside [a, b]."""
    return np.clip(np.minimum(xc + dx / 2, b) - np.maximum(xc - dx / 2, a), 0, None) / dx


def rect_mask(X, Y, dx, P, x0, x1, y0, y1):
    """Periodic rectangle, a node is inside when >= half of its control volume is, per axis."""
    m = np.zeros(X.shape, bool)
    for sx in (-P, 0, P):
        for sy in (-P, 0, P):
            fx = frac1d(X, dx, x0 + sx, x1 + sx); fy = frac1d(Y, dx, y0 + sy, y1 + sy)
            m |= (fx >= 0.5 - 1e-9) & (fy >= 0.5 - 1e-9)
    return m


def disc_mask(X, Y, P, cx, cy, r):
    dxp = (X - cx + P / 2) % P - P / 2; dyp = (Y - cy + P / 2) % P - P / 2
    return dxp ** 2 + dyp ** 2 <= r ** 2 + 1e-18


# ------------------------------------------------------------------------------------------------ geometry
def geometry(npad, dx, layers, esl=None, stubs=True, vias=True, l7lands=True, dots=True, back_ground=False,
             legacy=False, l7_ground=False):
    """Return (z, er, cond[nx, ny, nz] int, names).  cond: 0 free, -1 ground, 1.. conductor ids.

    Conductors: L5 column combs C0..C(n-1) (the gerber's 'TrackY', bus along y at x = 0.78 (i+1)),
    L6 row combs R0..R(n-1) (the gerber's 'TrackX', bus along x at y = 0.78 j), then ESL strips E0..E(n-1)
    running along y, centred on pad columns + esl (mm)."""
    z, er, rng = zgrid(layers)
    nz = len(z)
    P = npad * PITCH
    N = int(round(P / dx))
    assert abs(N * dx - P) < 1e-12, "dx must divide the patch"
    if legacy:
        xs = (np.arange(N) + 0.5) * dx
    else:
        # put the nodes so that no node centre falls on a pad edge (x = 0.05 mm + k 0.78)
        off = 0.0
        if np.any(np.abs(((np.arange(N) * dx - 0.05e-3) / PITCH) % 1) < 1e-6):
            off = 0.5
        xs = (np.arange(N) + off) * dx
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    cond = np.zeros((N, N, nz), np.int32)
    names = [f"C{i}" for i in range(npad)] + [f"R{j}" for j in range(npad)]
    cid = {nm: k + 1 for k, nm in enumerate(names)}

    def paint(layer, mask, o, only_free=False):
        k0, k1 = rng[layer]
        for k in range(k0, k1 + 1):
            a = cond[:, :, k]
            a[mask & ((a == 0) if only_free else True)] = o

    if legacy:
        # cap3d.py, verbatim geometry: 2 x 2 cell, owners (0,0)->1 (0,1)->3 (1,0)->2 (1,1)->4,
        # column combs (1, 4) bussed on L6, row combs (2, 3) bussed on L5, pads centred on nodes, no stubs.
        assert npad == 2
        names = ["A", "B", "C", "D"]
        owners = {(0, 0): 1, (1, 0): 2, (0, 1): 3, (1, 1): 4}
        for (ci, cj), o in owners.items():
            cx, cy = (ci + .5) * PITCH, (cj + .5) * PITCH
            paint("L4", (abs(X - cx) <= .34e-3) & (abs(Y - cy) <= .34e-3), o)
            for L in ("L5", "L6"):
                paint(L, (X - cx) ** 2 + (Y - cy) ** 2 <= .25e-3 ** 2, o)
        f = lambda u, c: (abs(((u - c + .78e-3) % 1.56e-3) - .78e-3) <= .05e-3)
        paint("L6", f(X, .5 * PITCH + .39e-3), 1, True); paint("L6", f(X, 1.5 * PITCH + .39e-3), 4, True)
        paint("L5", f(Y, .5 * PITCH + .39e-3), 2, True); paint("L5", f(Y, 1.5 * PITCH + .39e-3), 3, True)
        if esl is not None:
            f2 = lambda u, c: abs(((u - c + .78e-3) % 1.56e-3) - .78e-3) <= .275e-3
            for s, o in ((0, 5), (1, 6)):
                paint("ESL", f2(X, (.5 + s) * PITCH + esl * 1e-3), o)
            names += ["E0", "E1"]
    else:
        for i in range(npad):
            for j in range(npad):
                cx, cy = (i + .5) * PITCH, (j + .5) * PITCH
                col = (i + j) % 2 == 0
                o = cid[f"C{i}"] if col else cid[f"R{j}"]
                paint("L4", rect_mask(X, Y, dx, P, cx - PAD / 2, cx + PAD / 2, cy - PAD / 2, cy + PAD / 2), o)
                if dots:
                    for L in ("L5", "L6"):
                        paint(L, disc_mask(X, Y, P, cx, cy, DOT_R), o)
                if l7lands:
                    paint("L7", disc_mask(X, Y, P, cx, cy, L7_R), o)
                if stubs:
                    if col:   # L5 stub from the land centre +x to the bus at x = cx + 0.39
                        paint("L5", rect_mask(X, Y, dx, P, cx, cx + PITCH / 2, cy - STUB_W / 2, cy + STUB_W / 2), o)
                    else:     # L6 stub -y to the bus at y = cy - 0.39
                        paint("L6", rect_mask(X, Y, dx, P, cx - STUB_W / 2, cx + STUB_W / 2, cy - PITCH / 2, cy), o)
                if vias:
                    k0 = rng["L4"][0]; k1 = rng["L7"][1]
                    m = disc_mask(X, Y, P, cx, cy, VIA_R)
                    for k in range(k0, k1 + 1):
                        cond[:, :, k][m] = o
        for i in range(npad):       # buses, painted only where free (they do not touch other lands)
            bx = (i + 1) * PITCH
            paint("L5", rect_mask(X, Y, dx, P, bx - BUS_W / 2, bx + BUS_W / 2, -1, 1), cid[f"C{i}"], True)
        for j in range(npad):
            by = j * PITCH
            paint("L6", rect_mask(X, Y, dx, P, -1, 1, by - BUS_W / 2, by + BUS_W / 2), cid[f"R{j}"], True)
        if esl is not None:
            for s in range(npad):
                c = (s + .5) * PITCH + esl * 1e-3
                nm = f"E{s}"; names.append(nm); cid[nm] = len(names)
                paint("ESL", rect_mask(X, Y, dx, P, c - ESL_W / 2, c + ESL_W / 2, -1, 1), cid[nm])
    cond[:, :, 0] = -1                         # mesh
    if l7_ground:
        cond[:, :, rng["L7"][1]] = -1
    if back_ground:
        cond[:, :, -1] = -1
    return z, er, cond, names


# --------------------------------------------------------------------------------------------------- solve
def maxwell(z, er, cond, dx, n_cond, rtol=1e-8, maxiter=20000, verbose=False):
    """Maxwell capacitance matrix [F] of conductors 1..n_cond in the periodic patch."""
    N = cond.shape[0]; nz = len(z)
    dz = np.diff(z)
    idx = lambda i, j, k: (k * N * N + j * N + i)
    rows, cols, vals = [], [], []
    for k in range(nz - 1):
        g = EPS0 * er[k] * dx * dx / dz[k]
        i = np.arange(N * N) + k * N * N
        rows.append(i); cols.append(i + N * N); vals.append(np.full(N * N, g))
    I, J = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
    for k in range(nz):
        e = 0.0
        if k > 0: e += er[k - 1] * dz[k - 1] / 2
        if k < nz - 1: e += er[k] * dz[k] / 2
        g = EPS0 * e
        a = idx(I, J, k).ravel(); b = idx((I + 1) % N, J, k).ravel(); c = idx(I, (J + 1) % N, k).ravel()
        rows += [a, a]; cols += [b, c]; vals += [np.full(a.size, g), np.full(a.size, g)]
    r = np.concatenate(rows); c = np.concatenate(cols); v = np.concatenate(vals)
    ntot = N * N * nz
    W = sp.coo_matrix((v, (r, c)), shape=(ntot, ntot)).tocsr(); W = W + W.T
    L = (sp.diags(np.asarray(W.sum(1)).ravel()) - W).tocsr()
    cf = cond.transpose(2, 1, 0).ravel()
    free = np.where(cf == 0)[0]
    Lff = L[free][:, free].tocsr(); Lfd = L[free]
    dinv = 1.0 / Lff.diagonal()
    M = sl.LinearOperator(Lff.shape, matvec=lambda x: x * dinv)
    Cm = np.zeros((n_cond, n_cond)); info_all = []
    for o in range(1, n_cond + 1):
        phi = np.zeros(ntot); phi[cf == o] = 1.0
        b = -Lfd @ phi
        it = [0]
        def cb(_): it[0] += 1
        x, info = sl.cg(Lff, b, M=M, rtol=rtol, maxiter=maxiter, callback=cb)
        phi[free] = x
        Q = L @ phi
        for p in range(1, n_cond + 1):
            Cm[p - 1, o - 1] = Q[cf == p].sum()
        info_all.append((info, it[0]))
        if verbose:
            print(f"   conductor {o}/{n_cond}: cg info {info}, {it[0]} iterations", flush=True)
    return Cm, info_all


def float_reduce(C, keep):
    """Maxwell matrix of the conductors `keep` with every other conductor floating (net charge 0)."""
    keep = np.asarray(keep); fl = np.setdiff1d(np.arange(C.shape[0]), keep)
    if fl.size == 0:
        return C[np.ix_(keep, keep)]
    return C[np.ix_(keep, keep)] - C[np.ix_(keep, fl)] @ np.linalg.solve(C[np.ix_(fl, fl)], C[np.ix_(fl, keep)])


# --------------------------------------------------------------------------------------------- summaries
def summarise(C, names, npad, scale):
    """Per-strip quantities [pF] from the Maxwell matrix of an n x n supercell (n >= 4) or the legacy 2 x 2."""
    S = C * scale * 1e12
    nm = {n: k for k, n in enumerate(names)}
    out = {}
    for view, pre, other in (("L5 column comb", "C", "R"), ("L6 row comb", "R", "C")):
        tot, xv, n1, n2, esl, esl_own, gnd = [], [], [], [], [], [], []
        for i in range(npad):
            a = nm[f"{pre}{i}"]
            tot.append(S[a, a])
            xv.append(-sum(S[a, nm[f"{other}{j}"]] for j in range(npad)))
            if npad >= 4:
                n1.append(-(S[a, nm[f"{pre}{(i + 1) % npad}"]] + S[a, nm[f"{pre}{(i - 1) % npad}"]]) / 2)
            else:      # +-1 are one conductor in a 2-cell (and +-2 are the comb itself)
                n1.append(-S[a, nm[f"{pre}{(i + 1) % npad}"]] / 2)
            if npad >= 4:
                n2.append(-S[a, nm[f"{pre}{(i + 2) % npad}"]] / 2)   # +-2 are one conductor in a 4-cell
            es = [nm[n] for n in names if n.startswith("E")]
            esl.append(-sum(S[a, e] for e in es))
            if pre == "C" and es:
                esl_own.append(-S[a, nm[f"E{i}"]])
            gnd.append(S[a].sum())
        d = dict(C_total=np.mean(tot), C_other_view=np.mean(xv), C_nb1_each=np.mean(n1), C_to_ground=np.mean(gnd),
                 spread_total=float(np.ptp(tot)))
        if n2: d["C_nb2_each"] = np.mean(n2)
        if esl and any(esl): d["C_to_ESL"] = np.mean(esl)
        if esl_own: d["C_to_ESL_above"] = np.mean(esl_own)
        out[view] = {k: round(float(v), 3) for k, v in d.items()}
    sym = float(np.abs(C - C.T).max() / np.abs(C).max())
    out["asymmetry"] = sym
    return out


# ------------------------------------------------------------------------------------------------ cases
def make(name, dx=20e-6, npad=4):
    """Case name -> (layers, geometry kwargs).  Names: old_* , prod_* (see the dictionary below)."""
    nom = (4.1, 3.5, 3.35); lo = (3.9, 3.2, 3.2); hi = (4.4, 3.8, 3.5)
    C = {
        # old stack, new rasteriser and gerber copper (zero thickness), L7 ground as in cap3d.py's base case
        "old_gerber_L7gnd": (stack_old(), dict(l7_ground=True, stubs=True, vias=False, l7lands=False)),
        "old_gerber_noL7": (stack_old(), dict(stubs=True, vias=False, l7lands=False)),
        "old_nostub_L7gnd": (stack_old(), dict(l7_ground=True, stubs=False, vias=False, l7lands=False)),
        # production stack, steps from bare to full copper
        "prod_bare": (stack_prod(nom, cu=False, back="rohacell"), dict(stubs=True, vias=False, l7lands=False)),
        "prod_cu": (stack_prod(nom, back="rohacell"), dict(stubs=True, vias=False, l7lands=False)),
        "prod_cu_vias": (stack_prod(nom, back="rohacell"), dict(stubs=True, vias=True, l7lands=False)),
        "prod_full": (stack_prod(nom, back="rohacell"), dict(stubs=True, vias=True, l7lands=True)),
        "prod_full_lo": (stack_prod(lo, back="rohacell"), dict()),
        "prod_full_hi": (stack_prod(hi, back="rohacell"), dict()),
        "prod_full_t208": (stack_prod(nom, t528=20.8e-6, back="rohacell"), dict()),
        "prod_full_neumann": (stack_prod(nom, back="neumann"), dict()),
        "prod_full_backgnd": (stack_prod(nom, back=None), dict(back_ground=True)),
        # with the resistive strips as conductors (aligned on pad columns, or straddling two columns)
        "prod_esl_aligned": (stack_prod(nom, back="rohacell"), dict(esl=0.0)),
        "prod_esl_straddle": (stack_prod(nom, back="rohacell"), dict(esl=0.39)),
        "prod_esl_aligned_t208_hi": (stack_prod(hi, t528=20.8e-6, back="rohacell"), dict(esl=0.0)),
        "prod_esl_aligned_lo": (stack_prod(lo, back="rohacell"), dict(esl=0.0)),
        "old_gerber_esl_aligned_L7gnd": (stack_old(), dict(l7_ground=True, esl=0.0, vias=False, l7lands=False)),
        "old_gerber_esl_straddle_L7gnd": (stack_old(), dict(l7_ground=True, esl=0.39, vias=False, l7lands=False)),
    }
    layers, kw = C[name]
    return layers, kw


def run_case(name, dx, npad, verbose=False, rtol=1e-8):
    t0 = time.time()
    if name.startswith("legacy"):
        # cap3d.py's own cases through this solver: legacy_<cap3d case>
        sub = name[len("legacy_"):]
        cfg = {"base_noESL_L7gnd": dict(), "noESL_noL7": dict(l7=False),
               "fr4_100um_noESL_L7gnd": dict(fr4=100e-6), "ESLfloat_aligned": dict(esl=0.0),
               "ESLfloat_straddle": dict(esl=0.39), "ESLaligned_noL7": dict(esl=0.0, l7=False),
               "ESLaligned_er4": dict(esl=0.0, er_ins=4.0, ins=50e-6)}[sub]
        st = {k: cfg[k] for k in ("fr4", "ins", "er_ins") if k in cfg}
        z, er, cond, names = geometry(2, 20e-6, stack_old(**st), esl=cfg.get("esl"), legacy=True,
                                      l7_ground=cfg.get("l7", True))
        C, info = maxwell(z, er, cond, 20e-6, len(names), rtol=1e-7, maxiter=8000, verbose=verbose)
        return dict(case=name, dx=20e-6, npad=2, names=names, C_cell_F=C.tolist(),
                    C_strip_pF=(C * 256 * 1e12).round(3).tolist(), seconds=time.time() - t0)
    layers, kw = make(name)
    z, er, cond, names = geometry(npad, dx, layers, **kw)
    C, info = maxwell(z, er, cond, dx, len(names), rtol=rtol, verbose=verbose)
    scale = PADS_PER_STRIP / (npad // 2)
    res = dict(case=name, dx=dx, npad=npad, names=names, nodes=int(cond.size),
               cg=[list(map(int, i)) for i in info], C_cell_F=C.tolist(), seconds=round(time.time() - t0, 1))
    res["grounded_ESL"] = summarise(C, names, npad, scale)
    nE = sum(n.startswith("E") for n in names)
    if nE:
        keep = [k for k, n in enumerate(names) if not n.startswith("E")]
        Cf = float_reduce(C, keep)
        res["floating_ESL"] = summarise(Cf, [names[k] for k in keep], npad, scale)
        # image fractions: charge on one floating resistive strip, pads at virtual ground
        ie = [k for k, n in enumerate(names) if n.startswith("E")][0]
        q = -C[keep, ie] / C[ie, ie]
        res["ESL_image"] = dict(on_pads_total=round(float(q.sum()), 4),
                                per_conductor={names[k]: round(float(v), 4) for k, v in zip(keep, q)},
                                to_other_ESL=round(float(-sum(C[k, ie] for k, n in enumerate(names)
                                                              if n.startswith("E") and k != ie) / C[ie, ie]), 4))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cases", nargs="+")
    ap.add_argument("--dx", type=float, default=20.0, help="lateral grid in um")
    ap.add_argument("--npad", type=int, default=4)
    ap.add_argument("--out", required=True)
    ap.add_argument("-v", action="store_true")
    ap.add_argument("--rtol", type=float, default=1e-8)
    ap.add_argument("--esl-w", type=float, default=486.0, help="resistive strip width in um (550 = the 12-14 runs)")
    a = ap.parse_args()
    ESL_W = a.esl_w * 1e-6
    eslkey = "" if abs(a.esl_w - 550.0) < 1e-9 else f"_eslw{a.esl_w:g}"
    out = {}
    try:
        out = json.load(open(a.out))
    except Exception:
        pass
    for c in a.cases:
        print(f"== {c} dx={a.dx} um npad={a.npad}", flush=True)
        r = run_case(c, a.dx * 1e-6, a.npad, a.v, a.rtol)
        key = c if c.startswith("legacy") else (f"{c}@dx{a.dx:g}_n{a.npad}" + ("" if a.rtol == 1e-8 else f"_rtol{a.rtol:g}")
                                                + (eslkey if "esl" in c else ""))
        out[key] = r
        print(json.dumps({k: v for k, v in r.items() if k not in ("C_cell_F", "cg")}, indent=1), flush=True)
        json.dump(out, open(a.out, "w"), indent=1)
