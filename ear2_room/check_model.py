#!/usr/bin/env python3
"""Could the objects of the EAR2 room model exist in the real world? Geometry checks on the merged part table.

    check_model.py [parts.json] [--day 2026-07-20 ...] [--tol 5] [--only overlap,support,rest,room,dates,mass,symmetry,fields]
                   [--all] [--jobs 4] [--json out.json] [--self-test]

Default: out/parts_all.json on 2026-06-29, 07-07, 07-20 and 08-05. Pairs are worked out once and then filtered by day.
How: every shape has an exact signed distance function sd(x) (< 0 inside, mm). For two parts, m = min over x of max(sdA, sdB). If m > 0
the parts are 2m apart (a lower limit of the gap); if m < 0 they share a region that holds a ball of diameter -2m, the "depth" below.
The overlap volume comes from 8192 quasi-random points. "clear" is the shortest shift along x, y or z that separates the pair.
Pairs inside the FLUKA hall and the plan are only looked at with --all. Paths (hoses, cables) are chains of flat-ended cylinders with ball joints. --all lists every line instead of the first ones.
"""
import argparse, bisect, collections, datetime, itertools, json, math, multiprocessing, os, re, sys
from pathlib import Path
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")   # small arrays: threads only get in the way
import numpy as np
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.transform import Rotation as Ro
from scipy.optimize import linear_sum_assignment
from scipy.stats import qmc
H = Path(__file__).resolve().parent
DAYS = ["2026-06-29", "2026-07-07", "2026-07-20", "2026-08-05"]
FIRST, LAST = "2026-06-29", "2026-08-10"
CARRY = ("fluka_floor", "fluka_roof", "fluka_wall", "fluka_shaft", "fluka_soil", "fluka_isr", "fluka_plug", "plan_lab_floor")
LIGHT = 0.2                                                                         # kg: floating things below this get one common line
NO_CARRY_MAT = {"gas_Ar", "He3", "vacuum", "air", "liquid_scint", "water"}          # they touch, but hold nothing

# Overlaps that are meant. (regex, regex, why). Geant4 needs the inner part as a daughter volume or a cut-out.
ALLOW = [
    (r"mx17_(cathode|window)", r"mx17_gas_", "foil inside the gas volume"),
    (r"mx17_", r"mx17_", "layers of one chamber"),
    (r"capsule_", r"capsule_", "stacked slices of the capsule"),
    (r"he3_", r"capsule_", "gas line screwed into the capsule"),
    (r"ls_pmt", r"ls_neck", "PMT inside the neck of the cell"),
    (r"(ls|arm)_.*liquid", r"ls_|arm_ls", "liquid in its own cell"),
    (r"(ls|arm|hold|bin).*clamp", r"ls_|hold_|arm_|bin_", "clamp drawn as a full block round what it holds"),
    (r"wall_", r"wall_", "layers of one SiPM wall"),
    (r"plastic\d_", r"plastic\d_", "pieces of one paddle"),
]
# Parts that nothing but gravity holds: they need something under them. Everything else counts as screwed or hung.
LOOSE = r"pf_(bpe|c3|ring|pb_[a-z]|brown|grey|pink|white|green|lipe|gasmon_base|sheet|target)|pile_|photo_(rack|nim|stand_\w+_top|spill|white|yellow|table|leak|floor|sector|ring)|target_"
# Mass of the whole object (kg): what such things weigh. Common knowledge, wide on purpose; not a source for a number.
WEIGH = [(r"^photo_rack$|cab_rack$", 60, 250, "19-inch rack with crates"), (r"photo_nim_\w+$", 8, 45, "NIM crate with modules"),
         (r"photo_white_pump$", 10, 80, "scroll or diaphragm pump"), (r"photo_leak", 30, 130, "pump cart or leak detector"),
         (r"photo_col_\w+?_(?=pl|pr|ba)", 60, 400, "one Al column of 3.9 m"), (r"b2_cell", 5, 14, "liquid cell with 5 to 7 L"),
         (r"wall_", 3, 10, "SiPM wall"), (r"mx17_", 3, 8, "chamber (module 4.5 kg in the CAD)"), (r"plastic\d_", 1, 4, "plastic paddle"),
         (r"photo_spill_[a-d]_|bin_[a-d]_", 1, 15, "plastic spill tray"), (r"pf_pink|pf_white_brick|pf_green_brick", 2, 30, "lead brick (5x10x20 cm: 11.4 kg)"),
         (r"pf_ring", 3, 15, "lead ring"), (r"pf_brown|pf_pb_[a-d]|pf_grey", 1, 60, "lead plate that people laid by hand or crane"),
         (r"photo_yellow_cyl", 5, 500, "covered cylinder"), (r"photo_crane_beam", 150, 900, "crane beam of 6.7 m"), (r"photo_hoist", 5, 60, "hand chain hoist")]
# Differences between the arms that SETUP.md explains: largest spread (mm) in U, V, W (kg in per cent)
SPREAD = [(r"mx17_", 35, 1, 1), (r"plastic", 3, 1, 5), (r"(arm_)?(early_)?ls_|.*flashbox", 32, 12, 12), (r"hold_", 3, 1, 8), (r"wall_|infn_|frame_", 3, 1, 1), (r"", 5, 5, 5)]
Q3 = qmc.Sobol(3, seed=1).random(2**15)


# ---------------------------------------------------------------- shapes
def edges(rings):
    a = np.vstack([np.asarray(r, float) for r in rings]); b = np.vstack([np.roll(np.asarray(r, float), -1, 0) for r in rings]); k = ((b - a)**2).sum(1) > 0
    return a[k], b[k], (b - a)[k], ((b - a)**2).sum(1)[k]
def poly_sd(P, E):
    """signed distance in a plane to a polygon with holes, given as edges (even-odd rule)"""
    a, b, e, L = E; x, y = P[:, :1], P[:, 1:2]; wx, wy = x - a[:, 0], y - a[:, 1]; t = np.clip((wx * e[:, 0] + wy * e[:, 1]) / L, 0, 1)
    d2 = ((wx - t * e[:, 0])**2 + (wy - t * e[:, 1])**2).min(1); up = (a[:, 1] > y) != (b[:, 1] > y)
    with np.errstate(divide="ignore", invalid="ignore"): xc = a[:, 0] + wy * e[:, 0] / e[:, 1]
    return np.where((up & (x < xc)).sum(1) % 2 == 1, -1, 1) * np.sqrt(d2)


def join(a, b):  return np.hypot(np.maximum(a, 0), np.maximum(b, 0)) + np.minimum(np.maximum(a, b), 0)


class Part:
    def __init__(s, p):
        s.p, s.id, s.shape = p, p["id"], p["shape"]
        s.pos = np.array(p.get("pos", [0, 0, 0]), float); s.R = Ro.from_euler("XYZ", p.get("rot") or [0, 0, 0], degrees=True).as_matrix()
        s.f, s.t = p.get("date_from") or "0", p.get("date_to") or "9"; g = s.shape
        if g == "box": s.half = np.array(p["size"], float) / 2; s.lo, s.hi = -s.half, s.half
        elif g in ("cyl", "tube", "cone"):
            r1, r2 = (p["r1"], p["r2"]) if g == "cone" else (p.get("r", p.get("r_out")),) * 2
            i1, i2 = (p.get("r1_in", 0), p.get("r2_in", 0)) if g == "cone" else (p.get("r_in", 0),) * 2
            h = p["h"] / 2; s.r = max(r1, r2)
            s.prof = [[i1, -h], [r1, -h], [r2, h], [i2, h]] if max(i1, i2) > 0 else [[-r1, -h], [r1, -h], [r2, h], [-r2, h]]
            s.prof = edges([s.prof]); s.lo, s.hi = np.array([-s.r, -h, -s.r]), np.array([s.r, h, s.r])
        elif g == "prism":
            s.rings = edges([p["poly"], *p.get("holes", [])]); a = np.array(p["poly"], float)
            s.lo, s.hi = np.array([a[:, 0].min(), 0, a[:, 1].min()]), np.array([a[:, 0].max(), p["h"], a[:, 1].max()])
        elif g == "path":
            s.pts = np.array(p["pts"], float); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(s.pts, axis=0), axis=1))]; k = int(np.clip(L[-1] / max(p["r"] / 2, 2), 2, 5000))
            s.mid = lambda t, L=L: np.stack([np.interp(t, L, s.pts[:, i]) for i in range(3)], 1); s.t_mid = np.linspace(0, L[-1], k); s.line = s.mid(s.t_mid); s.lo, s.hi = s.pts.min(0) - p["r"], s.pts.max(0) + p["r"]
        else: raise ValueError(f"{s.id}: unknown shape {g}")
        c = np.array(list(itertools.product(*zip(s.lo, s.hi)))) @ s.R.T + s.pos; s.wlo, s.whi = c.min(0), c.max(0)
        if g in ("cyl", "tube", "cone"):                                                    # tight box of a turned cylinder
            a = s.R[:, 1]; e = s.r * np.sqrt(np.maximum(0, 1 - a**2)) + h * abs(a); s.wlo, s.whi = s.pos - e, s.pos + e
        if g == "prism":
            v = np.array([[x, y, z] for y in (0, p["h"]) for x, z in p["poly"]]) @ s.R.T + s.pos; s.wlo, s.whi = v.min(0), v.max(0)
        s.straight = g == "box" and np.allclose(np.sort(abs(s.R), axis=1)[:, :2], 0, atol=1e-9)
        s.upright = g in ("box", "cyl", "tube", "prism") and abs(s.R[1, 1] - 1) < 1e-9      # the same section at every height
        s.vol = s.volume(); s.c = (s.wlo + s.whi) / 2

    def volume(s):
        p = s.p; g = s.shape; ar = lambda q: abs(sum(x0 * z1 - x1 * z0 for (x0, z0), (x1, z1) in zip(q, q[1:] + q[:1]))) / 2
        if g == "box": return float(np.prod(p["size"]))
        if g == "path": return math.pi * (p["r"]**2 - p.get("r_in", 0)**2) * float(np.linalg.norm(np.diff(s.pts, axis=0), axis=1).sum())
        if g == "prism": return (ar(p["poly"]) - sum(ar(h) for h in p.get("holes", []))) * p["h"]
        f = lambda a, b: math.pi * p["h"] / 3 * (a * a + a * b + b * b)
        if g == "cone": return f(p["r1"], p["r2"]) - f(p.get("r1_in", 0), p.get("r2_in", 0))
        r = p.get("r", p.get("r_out")); return f(r, r) - f(p.get("r_in", 0), p.get("r_in", 0))

    def sd(s, X):
        g = s.shape; L = (X - s.pos) @ s.R
        if g == "box":
            q = abs(L) - s.half; return np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(1), 0)
        if g == "prism": return join(poly_sd(L[:, [0, 2]], s.rings), abs(L[:, 1] - s.p["h"] / 2) - s.p["h"] / 2)
        if g in ("cyl", "tube"):
            q = np.hypot(L[:, 0], L[:, 2]); return join(np.maximum(q - s.r, s.p.get("r_in", 0) - q) if s.p.get("r_in") else q - s.r, abs(L[:, 1]) - s.p["h"] / 2)
        if g != "path": return poly_sd(np.c_[np.hypot(L[:, 0], L[:, 2]), L[:, 1]], s.prof)
        a, b = s.pts[:-1], s.pts[1:]; e = b - a; n = np.linalg.norm(e, axis=1); ok = n > 1e-9; a, b, e, n = a[ok], b[ok], e[ok], n[ok]
        w = L[:, None] - a; t = (w * e).sum(2) / n; rho = np.sqrt(np.maximum((w**2).sum(2) - t**2, 0))
        out = join(rho - s.p["r"], np.maximum(-t, t - n)).min(1); ax = np.hypot(rho, np.maximum(0, np.maximum(-t, t - n))).min(1)
        if len(s.pts) > 2: out = np.minimum(out, np.sqrt(((L[:, None] - s.pts[1:-1])**2).sum(2)).min(1) - s.p["r"])
        return np.maximum(out, s.p["r_in"] - ax) if s.p.get("r_in") else out

    def holds(s):
        """can it carry something? Not gas, not liquid, not an air duct, a cable or a plastic hose (a string or a chain does)"""
        return s.p.get("material") not in NO_CARRY_MAT and "duct" not in s.id and (s.shape != "path" or s.p.get("material") in ("Al", "Fe", "SS", "steel") or bool(re.search("string|cord|chain", s.id)))

    def over(s, X):
        """for an upright part: which points lie over its section"""
        Y = X.copy(); Y[:, 1] = (s.wlo[1] + s.whi[1]) / 2; return s.sd(Y) < 0

    def on(s, day): return s.f <= day <= s.t


def together(a, b): return max(a.f, b.f) <= min(a.t, b.t)


# ---------------------------------------------------------------- two parts
def meet_path(a, b, tol):
    """the same m for a hose or cable a, from the distance of its centre line to b (rounded ends)"""
    r, rb = a.p["r"], b.p["r"] if b.shape == "path" else 0; k = np.flatnonzero(((a.line > b.wlo - r - tol) & (a.line < b.whi + r + tol)).all(1))
    if not len(k): return np.inf, a.line[0]
    if b.shape == "path":
        u, e = b.pts[:-1], np.diff(b.pts, axis=0); n = np.maximum((e**2).sum(1), 1e-12)
        def f(X): w = X[:, None] - u; t = np.clip((w * e).sum(2) / n, 0, 1); return np.sqrt(((w - t[..., None] * e)**2).sum(2)).min(1) - rb
    else: f = b.sd
    v = f(a.line[k]); i = k[v.argmin()]; T = np.linspace(a.t_mid[max(i - 1, 0)], a.t_mid[min(i + 1, len(a.t_mid) - 1)], 41); X = a.mid(T); v = f(X); i = v.argmin()
    return float((v[i] - r) / 2 if v[i] > r else -min(r - v[i], 2 * r, 2 * rb or np.inf) / 2), X[i]


def meet(a, b, shift=None, enough=-np.inf):
    """m = min max(sdA, sdB): half the gap if > 0, minus half the depth if < 0. Stops as soon as m < enough"""
    d = np.zeros(3) if shift is None else np.asarray(shift, float)
    lo, hi = np.maximum(a.wlo + d, b.wlo), np.minimum(a.whi + d, b.whi)
    if a.straight and b.straight:                               # two boxes along the axes: exact
        g = lo - hi; return float(g.max() / 2 if g.max() < 0 else np.linalg.norm(np.maximum(g, 0)) / 2), (lo + hi) / 2
    lo, hi = np.minimum(lo, hi) - 1, np.maximum(lo, hi) + 1
    f = lambda X: np.maximum(a.sd(X - d), b.sd(X)); X = lo + Q3[:512] * (hi - lo); v = f(X); k = np.argsort(v)[:12]; X, v = X[k], v[k]
    frames = [np.eye(3), a.R, b.R]; w = (hi - lo) / 4; old = v[0]; RNG = np.random.default_rng(1)
    for i in range(34 if enough < 0 else 14):
        F = frames[i % 3]; g = np.abs(F.T) @ w
        Y = (X[:, None] + (RNG.uniform(-1, 1, (len(X), 14, 3)) * g) @ F.T).reshape(-1, 3); u = f(Y)
        X, v = np.r_[X, Y], np.r_[v, u]; k = np.argsort(v)[:12]; X, v = X[k], v[k]
        w = w * .72
        if v[0] < enough: break
        if i % 6 == 5:                                           # settled, and the steps are small already
            if i > 16 and old - v[0] < .004: break
            old = v[0]
    return float(v[0]), X[0]


def shared(a, b):
    """(volume, points) of the region that both parts fill"""
    best = None
    for p, q in ((a, b), (b, a)):                               # sample in the frame of the part whose box is cut smallest
        c = (np.array(list(itertools.product(*zip(q.lo, q.hi)))) @ q.R.T + q.pos - p.pos) @ p.R
        lo, hi = np.maximum(c.min(0), p.lo), np.minimum(c.max(0), p.hi); V = np.prod(np.maximum(hi - lo, 0))
        if best is None or V < best[0]: best = V, lo, hi, p
    V, lo, hi, p = best; X = (lo + Q3[:8192] * (hi - lo)) @ p.R.T + p.pos; k = (a.sd(X) < 0) & (b.sd(X) < 0)
    return V * float(k.mean()), X[k]
def overlap_volume(a, b): return shared(a, b)[0]


def clear_by(a, b, X=None):
    """shortest shift of a along an axis that separates it from b: (mm, '+y'). From every shared point: the way out of b plus the way out of a behind it"""
    if X is None: X = shared(a, b)[1]
    if a.straight and b.straight: k = [(b.whi[i] - a.wlo[i], "+" + "xyz"[i]) for i in range(3)] + [(a.whi[i] - b.wlo[i], "-" + "xyz"[i]) for i in range(3)]; return min((float(t), u) for t, u in k)
    if not len(X): X = meet(a, b)[1][None]
    out = []; X = X[:1500]
    for i, s in itertools.product(range(3), (1, -1)):
        u = np.eye(3)[i] * s; tot = 0
        for q, v in ((b, u), (a, -u)):
            t = np.zeros(len(X))
            for _ in range(45): t += np.maximum(-q.sd(X + t[:, None] * v), 0)
            tot = tot + t
        out.append((float(tot.max()), "+-"[s < 0] + "xyz"[i]))
    return min(out)


def near_m(a, b): return meet_path(a, b, 3000)[0] if a.shape == "path" else meet_path(b, a, 3000)[0] if b.shape == "path" else meet(a, b)[0]


JOBS, _W = 1, {}
def spread(f, todo, **shared_data):
    """[f(x) for x in todo] in JOBS processes; the workers inherit shared_data in _W"""
    _W.update(shared_data)
    if JOBS < 2 or len(todo) < 8 or "fork" not in multiprocessing.get_all_start_methods(): return [f(x) for x in todo]
    with multiprocessing.get_context("fork").Pool(JOBS) as q: return q.map(f, todo, chunksize=max(1, min(40, len(todo) // (4 * JOBS))))


def _pair(ij):
    a, b, tol = _W["P"][ij[0]], _W["P"][ij[1]], _W["tol"]
    return meet_path(a, b, tol) if a.shape == "path" else meet_path(b, a, tol) if b.shape == "path" else meet(a, b, enough=.5 * tol if allowed(a.id, b.id) else -np.inf)     # nested parts: contact is all we need
def pairs(P, tol, everything=True):
    """{(i, j): m} for every pair that is ever present together and closer than tol"""
    lo, hi = np.array([p.wlo for p in P]), np.array([p.whi for p in P]); todo = []; hall = ("fluka_", "plan_")
    for i, a in enumerate(P):
        for j in i + 1 + np.flatnonzero((np.maximum(lo[i], lo[i + 1:]) - np.minimum(hi[i], hi[i + 1:])).max(1) < tol):
            if together(a, P[j]) and (everything or not (a.id.startswith(hall) and P[j].id.startswith(hall))): todo.append((i, int(j)))
    return {k: v for k, v in zip(todo, spread(_pair, todo, P=P, tol=tol)) if 2 * v[0] < tol}


# ---------------------------------------------------------------- reports
def fam(i): return re.sub(r"\d+", "#", re.sub(r"_(?:[A-D])(?=_|$)", "_*", i))
def tokens(i): return re.sub(r"_[A-D]$", "", i)
def short(ids, n=4): ids = list(ids); return ", ".join(ids[:n]) + (f" +{len(ids) - n}" if len(ids) > n else "")
def grouped(ids):
    c = collections.Counter(fam(i) for i in ids); one = {fam(i): i for i in ids}
    return [f if n > 1 else one[f] for f, n in c.items()], c
def allowed(a, b):
    for x, y, why in ALLOW:
        for p, q in ((a, b), (b, a)):
            if re.match(x, p) and re.match(y, q):
                arm = [re.findall(r"_([A-D])(?:_|$)", k)[-1:] for k in (a, b)]
                if arm[0] == arm[1]: return why
    return None


def head(t): print(f"\n== {t}")
def table(rows, n):
    for r in rows[:n]: print("  " + r)
    if len(rows) > n: print(f"  ... {len(rows) - n} more (--all)")


def _row(k):
    """the report line of one kind of pair"""
    L = _W["kinds"][k]; L.sort(key=lambda q: -q[0]); dep, a, b, x, d = L[0]
    if a.vol > b.vol: a, b = b, a
    v, X = shared(a, b)
    if not v and "path" in (a.shape, b.shape):               # only the rounded end of a cable reaches in
        hit = next((q for q in L[1:] if shared(q[1], q[2])[0] > 0), None)
        if hit is None: return None
        dep, a, b, x, d = hit; a, b = (b, a) if a.vol > b.vol else (a, b); v, X = shared(a, b)
    s, ax = clear_by(a, b, X); fr = v / a.vol if a.vol else 0
    err = math.hypot(*(p.p.get(e) or 0 for p in (a, b) for e in ("pos_err_mm", "size_err_mm")))
    # model error: more than the stated errors allow, or one part mostly inside the other
    kind = "ERROR" if fr > .5 or s > max(2 * err, 3) else "within errors" if s <= max(err, 1) else "unclear"
    return dict(kind=kind, depth=round(dep, 1), clear=round(s, 1), axis=ax, cm3=round(v / 1000, 2), frac=round(fr, 3), a=a.id, b=b.id, n=len(L), err=round(err), days=d, **{"from": max(a.f, b.f, FIRST)[5:]}, at=[round(float(q)) for q in x])


def check_overlap(P, C, days, n, res, eps):
    G, nest = collections.defaultdict(list), collections.Counter()
    for (i, j), (m, x) in C.items():
        if -2 * m <= eps: continue
        a, b = P[i], P[j]; d = [k[5:] for k in days if a.on(k) and b.on(k)]
        why = allowed(a.id, b.id)
        if why: nest[why] += 1; continue
        G[tuple(sorted((fam(a.id), fam(b.id))))].append((-2 * m, a, b, x, d))
    rows = [r for r in spread(_row, list(range(len(G))), kinds=list(G.values())) if r]
    o = {"ERROR": 0, "unclear": 1, "within errors": 2}
    rows.sort(key=lambda r: (o[r["kind"]], -r["clear"])); res["overlap"] = rows
    c = collections.Counter(r["kind"] for r in rows)
    head(f"INTERPENETRATION: {len(rows)} kinds of pair, " + ", ".join(f"{v} {k}" for k, v in c.items()) + f" (> {eps} mm deep; one line per kind, deepest pair shown)")
    print("  verdict       clear by      depth  volume    of smaller  stated err  pair (smaller into larger) [n alike] at x,y,z; days if not all")
    table([f"{r['kind']:13s} {r['clear']:6.1f} {r['axis']} {r['depth']:8.1f} {r['cm3']:9.4g} cm3 {100 * r['frac']:5.1f} % {r['err']:6d} mm    {r['a']} > {r['b']}"
           + (f" [{r['n']}]" if r["n"] > 1 else "") + f" at {','.join(map(str, r['at']))}" + ("" if len(r["days"]) == len(days) else f"; {' '.join(r['days']) or 'only around ' + r['from']}") for r in rows], n)
    if nest: print("  allowed nesting (Geant4 needs daughters or cut-outs): " + "; ".join(f"{k}: {v}" for k, v in nest.most_common()))
    twins = [f"{P[i].id} = {P[j].id}" for (i, j), (m, x) in C.items() if m < -.02 and .8 < P[i].vol / max(P[j].vol, 1e-9) < 1.25 and np.abs(P[i].c - P[j].c).max() < 15
             and overlap_volume(P[i], P[j]) > .7 * max(P[i].vol, P[j].vol)]
    res["duplicates"] = twins
    if twins: print("  drawn twice: " + short(twins, 12))


def drop(p, others, reach=6000, memo={}):
    """vertical rays from the underside of p down to the other parts: (points, distance, index), others"""
    others = [q for q in others if q is not p and (np.maximum(q.wlo, p.wlo) <= np.minimum(q.whi, p.whi))[[0, 2]].all() and q.wlo[1] <= p.whi[1] and q.holds()]; key = (id(p), tuple(sorted(map(id, others))))
    if key in memo: return memo[key]
    B = underside(p)[0][:240]; T, I = np.full(len(B), np.inf), np.full(len(B), -1)
    for k, q in enumerate(others):
        r = np.flatnonzero(((B[:, [0, 2]] >= q.wlo[[0, 2]]) & (B[:, [0, 2]] <= q.whi[[0, 2]])).all(1)); X = B[r] - [0, .01, 0]
        if not len(r): continue
        if q.upright:
            t = np.maximum(X[:, 1] - q.whi[1], 0); w = q.over(X) & (X[:, 1] > q.wlo[1]) & (t < T[r]); T[r[w]], I[r[w]] = t[w], k; continue
        t = np.maximum(X[:, 1] - q.whi[1] - .5, 0) if len(r) else np.zeros(0)                    # start just above the part, stop below it
        for _ in range(60):
            if not len(r): break
            s = q.sd(X - np.c_[t * 0, t, t * 0]); t = t + np.maximum(s, 0); hit = s < .1; w = r[hit]; o = t[hit] < T[w]; T[w[o]], I[w[o]] = t[hit][o], k
            go = ~hit & (t < reach) & (X[:, 1] - t > q.wlo[1]); r, X, t = r[go], X[go], t[go]
    memo[key] = B, T, I, others; return memo[key]
def below(p, others):
    """what is straight under a part: (gap, id)"""
    B, T, I, O = drop(p, others)
    return (float(T.min()), O[I[T.argmin()]].id) if len(T) and np.isfinite(T.min()) else (np.inf, None)


def underside(p, n=700):
    """points on the lower skin of a part, evenly spread in plan"""
    X = np.c_[p.wlo[0] + Q3[:n, 0] * (p.whi[0] - p.wlo[0]), np.full(n, p.wlo[1] - 1), p.wlo[2] + Q3[:n, 1] * (p.whi[2] - p.wlo[2])]
    if p.upright: X[:, 1] = p.wlo[1]; return X[p.over(X)], p.wlo[1]
    go = np.arange(len(X))
    for _ in range(80):                                          # points that rise past the part are beside it
        d = p.sd(X[go]); X[go, 1] += np.maximum(d, 0); go = go[(d > .001) & (X[go, 1] < p.whi[1] + 1)]
        if not len(go): break
    return X[(p.sd(X) < .01) & (X[:, 1] < p.whi[1] + .5)], p.wlo[1]


def support(P, C, day, tol):
    """(supported set, floating groups) from contacts within tol"""
    on = [i for i, p in enumerate(P) if p.on(day)]; s = set(on); N = collections.defaultdict(set)
    for (i, j), (m, x) in C.items():
        if i in s and j in s and 2 * m <= tol: N[i].add(j); N[j].add(i)
    seen = {i for i in on if P[i].id.startswith(CARRY)}; todo = list(seen)
    while todo:
        i = todo.pop()
        for j in N[i] - seen:
            if P[i].holds() or "duct" in P[i].id and "duct" in P[j].id: seen.add(j); todo.append(j)          # a duct carries duct
    left, groups = s - seen, []
    while left:
        i = left.pop(); g, todo = {i}, [i]
        while todo:
            for j in N[todo.pop()] & left: left.discard(j); g.add(j); todo.append(j)
        groups.append(sorted(g, key=lambda i: -(P[i].p.get("kg") or 0)))
    return seen, sorted(groups, key=lambda g: -sum(P[i].p.get("kg") or 0 for i in g))


def _held(m):
    P, tol = _W["P"], _W["tol"]
    g, seen = m["g"], m["seen"]
    lo, hi = np.array([p.wlo for p in P]), np.array([p.whi for p in P]); near = []
    for path, k in ((False, 80), (True, 6)):                     # candidates, nearest bounding box first
        S = np.array([j for j in seen if P[j].holds() and (P[j].shape == "path") == path], int); G = np.array([i for i in g if P[i].holds()] or g)      # a cable does not carry the rest
        if not len(S): continue
        D = (np.maximum(np.maximum(lo[G][:, None] - hi[S][None], lo[S][None] - hi[G][:, None]), 0)**2).sum(2)**.5
        near += [(D.flat[q], int(G[q // len(S)]), int(S[q % len(S)])) for q in np.argsort(D, axis=None, kind="stable")[:k]]
    gap, i, j = np.inf, g[0], None
    for d, a, b in sorted(near):
        if d >= gap: break
        gap, i, j = min((gap, i, j), (max(0, 2 * near_m(P[a], P[b])), a, b), key=lambda q: q[0])
    err = math.hypot(*(P[q].p.get("pos_err_mm") or 0 for q in (i, j) if q is not None))
    low = min(g, key=lambda i: P[i].wlo[1]); down, what = below(P[low], [P[q] for q in seen])
    return dict(ids=[P[q].id for q in g], alike=len({a for a in m["arms"]}), kg=sum(P[q].p.get("kg") or 0 for q in g), days=sorted(m["d"]), gap=round(gap), by=P[i].id, to=P[j].id if j is not None else None, err=round(err),
                     kind="CARRIER MISSING" if gap > max(err, 2 * tol) else "close the gap", below=[None if down == np.inf else round(down), what])


def check_support(P, C, days, tol, n, res):
    F = {}
    for day in days:
        seen, groups = support(P, C, day, tol)
        for g in groups: F.setdefault(tuple(sorted(P[i].id for i in g)), [g, [], set(seen)])[1].append(day[5:]); seen |= set(g)
    M = {}                                                       # the same thing on four arms or on several days: one line
    for ids, (g, d, seen) in F.items():
        k = tuple(sorted({fam(i) for i in ids})); k = ("the set-up",) if any(i.startswith("frame_post") for i in ids) and any(i.startswith("mx17_") for i in ids) else k
        m = M.setdefault(k, dict(g=g, seen=seen, d=set(), n=0, arms=[])); m["d"] |= set(d); m["arms"].append(ids); m["n"] = max(m["n"], len(ids))
        if len(g) > len(m["g"]): m["g"], m["seen"] = g, seen
    rows = spread(_held, list(M.values()), P=P, tol=tol)
    rows.sort(key=lambda r: (r["kind"] != "CARRIER MISSING", -r["kg"])); res["floating"] = rows; light = [r for r in rows if r["kg"] < LIGHT] if n < 10**6 else []; rows = [r for r in rows if r not in light]; c = collections.Counter(r["kind"] for r in rows)
    head(f"FLOATING: {len(rows)} things without a chain of contacts (gap <= {tol:g} mm) to floor, walls or roof (heaviest first; then it counts as held for the next); " + ", ".join(f"{v} {k}" for k, v in c.items()))
    print("  verdict          kg, what: gap to the nearest held part (stated error); what is straight below")
    for r in rows[:n]:
        f, c = grouped(r["ids"]); e = "" if len(r["days"]) == len(days) else f"; {' '.join(r['days'])}"
        print(f"  {r['kind']:15s} {r['kg']:7.2f}  {short(f, 4)}" + (f" ({len(r['ids'])} parts)" if len(r["ids"]) > 1 else "") + (f" x{r['alike']}" if r["alike"] > 1 else "") + f": {r['gap']} mm ({r['err']}) from {r['by'] + ' to ' if len(r['ids']) > 1 else ''}{r['to']}" + (f"; below: {r['below'][1]}, {r['below'][0]} mm" if r["below"][1] else "") + e)
    if len(rows) > n: print(f"  ... {len(rows) - n} more (--all)")
    if light: print(f"  and {sum(r['alike'] for r in light)} light things below {LIGHT} kg, largest gap {max(r['gap'] for r in light)} mm: " + short(sorted({fam(r["ids"][0]) for r in light}), 6))


def check_setup_stands(P, C, days, tol, res):
    """the frame with all that hangs on it as one body: is its centre of mass between the places that carry it?"""
    own = re.compile(r"b2_|vs_wallclamp|vs_pmt|fin_spacer|frame_|bin_|hold_|bracket_|chk_corner|mx17_|wall_|plastic|ls_|arm_|infn_|capsule"); res["setup"] = {}
    for day in days:
        on = {i for i, p in enumerate(P) if p.on(day)}; body = [i for i in on if own.match(P[i].id)]
        if not any(P[i].id.startswith("frame_post") for i in body): continue
        kg = np.array([P[i].p.get("kg") or 0 for i in body]); c = (kg[:, None] * np.array([P[i].c for i in body])).sum(0) / kg.sum(); b = set(body); X, by = [], set(); held = support(P, {k: v for k, v in C.items() if not b & set(k)}, day, tol)[0]     # what stands without the set-up
        for (i, j), (m, x) in C.items():
            if 2 * m <= tol and i in on and j in on and (i in b) != (j in b):
                k = j if i in b else i; q = P[k]
                if k in held and q.holds() and q.id.startswith(("photo_", "room_", "fluka_floor", "pf_", "pile_")): X.append(x); by.add(q.id)
        out = _outside(np.array(X).reshape(-1, 3), c[[0, 2]]) if X else np.inf; res["setup"][day] = dict(kg=round(float(kg.sum()), 1), centre=[round(float(q)) for q in c], outside=None if np.isinf(out) else round(out), by=sorted(by))
        print(f"  the set-up as one body on {day[5:]}: {kg.sum():.0f} kg without cables, centre of mass x {c[0]:.0f}, z {c[2]:.0f}; carried by {short(sorted(by), 5) or 'nothing'}: " + ("stands" if out <= 0 else "NOTHING CARRIES IT" if np.isinf(out) else f"TIPS, centre of mass {out:.0f} mm outside"))


def _outside(X, c):
    if not len(X): return np.inf
    try: e = ConvexHull(X[:, [0, 2]]).equations; return float((e[:, :2] @ c + e[:, 2]).max())
    except (QhullError, ValueError, IndexError): return float(np.linalg.norm(X[:, [0, 2]] - c, axis=1).min())
def _rest(i):
    """(rank, part, message, days) if part i would fall or tip on one of the days"""
    P, tol, p, row = _W["P"], _W["tol"], _W["P"][i], None
    for day in _W["days"]:
        if not p.on(day): continue
        B, T, I, O = drop(p, [q for q in P if q.on(day)]); c = p.c[[0, 2]]
        if p.shape == "prism" and p.upright:
            from shapely.geometry import Polygon
            g = Polygon(p.p["poly"], p.p.get("holes", [])).centroid; c = (p.R @ [g.x, 0, g.y] + p.pos)[[0, 2]]
        if not np.isfinite(T).any(): row = row or [1e5, i, "has nothing under it down to the floor", []]; row[3].append(day[5:]); continue
        on = [x for (a, b), (m, x) in _W["C"].items() if i in (a, b) and 2 * m <= tol and x[1] < p.wlo[1] + 10 and P[a + b - i].on(day) and P[a + b - i].holds() and P[a + b - i].wlo[1] < p.wlo[1]]      # contacts that the rays miss
        out = _outside(np.vstack([B[T <= tol], *[x[None] for x in on]]), c); first = float(T.min())
        if out <= 10: continue
        names = lambda k: short([O[j].id for j, _ in collections.Counter(I[k]).most_common()], 3)
        if row is None:
            D = np.unique(np.ceil(T[np.isfinite(T)])); k = bisect.bisect_left(D, True, key=lambda d: _outside(B[T <= d + .01], c) <= 5); low = D[k] if k < len(D) else None
            msg = f"hangs {first:.0f} mm above {names(T <= first + 1)}" if first > tol else f"tips, centre of mass {out:.0f} mm outside {names(T <= tol)}"
            if low is not None: msg += f"; rests {'level' if low - first < 6 else f'tilted by {low - first:.0f} mm'} if lowered by {low:.0f} mm" + (f" onto {names(T <= low)}" if first <= tol else "")
            row = [first if first > tol else -1 / out, i, msg, []]
        row[3].append(day[5:])
    return row


def check_rest(P, C, days, tol, n, res):
    """loose things: is there something under them, and does the centre of mass lie over it? If not, how much lower would it rest?"""
    L = [r for r in spread(_rest, [i for i, p in enumerate(P) if re.match(LOOSE, p.id) and p.shape != "path"], P=P, C=C, tol=tol, days=days) if r]
    L.sort(key=lambda r: -r[0]); res["rest"] = [dict(id=P[i].id, problem=m, days=d) for _, i, m, d in L]
    head(f"LOOSE THINGS THAT WOULD FALL OR TIP: {len(L)} (parts held by gravity only)")
    table([f"{P[i].id} ({P[i].p.get('kg') or 0:.1f} kg) {m}" + ("" if len(d) == len(days) else f"; {' '.join(d)}") for _, i, m, d in L], n)


def check_room(P, C, n, res):
    W = [p for p in P if p.id.startswith("fluka_wall")]; fl = [p for p in P if p.id.startswith("fluka_floor")]; rf = [p for p in P if p.id.startswith("fluka_roof") and p.shape == "prism"]
    if not (W and fl and rf): return print("\n== HALL: walls, floor or roof not found")
    def ray(d):
        x, t = np.array([[0., 1500., 0.]]), 0
        for _ in range(200):
            s = min(w.sd(x + t * np.array(d))[0] for w in W); t += max(s, 0)
            if s < .01 or t > 2e4: break
        return t
    lo, hi = np.array([-ray([-1, 0, 0]), max(p.whi[1] for p in fl), -ray([0, 0, -1])]), np.array([ray([1, 0, 0]), min(p.wlo[1] for p in rf), ray([0, 0, 1])])
    head(f"HALL: inside x {lo[0]:.0f}..{hi[0]:.0f}, y {lo[1]:.0f}..{hi[1]:.0f}, z {lo[2]:.0f}..{hi[2]:.0f}"); rows = []
    i0 = {id(p): i for i, p in enumerate(P)}; hull = {i for i, p in enumerate(P) if p.id.startswith("fluka_")}; cut = {q for k, (m, _) in C.items() if m < -.75 and hull & set(k) for q in k}
    side = [("south wall", 0, 0), ("floor", 1, 0), ("west wall", 2, 0), ("north wall", 0, 1), ("ceiling", 1, 1), ("east wall", 2, 1)]
    for p in P:
        if p.p.get("group") in ("building", "room") or p.id.startswith("fluka_"): continue
        plo, phi = p.wlo, p.whi
        if p.shape == "path":                                    # flat ends, not the rounded box
            Q = np.array(p.p["pts"], float); e = np.diff(Q, axis=0); w = p.p["r"] * np.sqrt(np.maximum(1 - (e / np.linalg.norm(e, axis=1)[:, None])**2, 0)); plo = np.minimum(Q[:-1] - w, Q[1:] - w).min(0) + p.pos; phi = np.maximum(Q[:-1] + w, Q[1:] + w).max(0) + p.pos
        if C and not (p.c < lo).any() and not (p.c > hi).any() and i0[id(p)] not in cut: continue      # in a hole or a doorway, touching nothing
        for w, a, k in side:
            d = (lo[a] - plo[a]) if k == 0 else (phi[a] - hi[a])
            if d > .5: rows.append((d, f"{p.id} goes {d:.0f} mm beyond the {w} face"))
    rows.sort(reverse=True); res["hall"] = [r[1] for r in rows]; table([r[1] for r in rows], n)
    if not rows: print("  no part goes into a wall, the floor or the ceiling")
    # the door opening and a passage of 800 mm behind it; the crane beam
    lint = [p for p in W if "lintel" in p.id]
    if lint:
        l = lint[0]; box = Part(dict(id="passage", shape="box", size=[l.whi[0] - l.wlo[0] + 800, l.wlo[1] - lo[1] - 10, l.whi[2] - l.wlo[2] - 2], pos=[(l.wlo[0] + l.whi[0] + 800) / 2, (l.wlo[1] + lo[1]) / 2 + 3, l.c[2]]))
        hit = [p.id for p in P if p.p.get("group") not in ("room", "building") and not p.id.startswith("fluka_") and (np.maximum(p.wlo, box.wlo) < np.minimum(p.whi, box.whi)).all() and meet(p, box)[0] < -.5]
        res["door"] = hit; print("  door opening and the 800 mm behind it: " + (short(hit, 8) if hit else "free"))
    for c in [p for p in P if "crane" in p.id]:
        L = sorted((round(2 * meet(c, p)[0]), p.id) for p in P if p is not c and "crane" not in p.id and (np.maximum(p.wlo, c.wlo) - np.minimum(p.whi, c.whi)).max() < 150)
        print(f"  {c.id}: {hi[1] - c.whi[1]:.0f} mm below the ceiling, {hi[0] - c.whi[0]:.0f} mm from the north wall; within 150 mm: " + (short([f"{i} {d} mm" for d, i in L], 6) or "nothing"))


def check_dates(P, C, tol, n, res, epochs):
    day = lambda s, k: (datetime.date.fromisoformat(s) + datetime.timedelta(k)).isoformat(); rows = []
    for p in P:
        for k in ("date_from", "date_to"):
            d = p.p.get(k)
            if d and not FIRST <= d <= LAST: rows.append(f"{p.id}: {k} {d} is outside the campaign")
        if p.f > p.t: rows.append(f"{p.id}: date_from after date_to")
    stem = lambda i: re.sub(r"_(june|july|jul|aug|old|new|before|after)(?=_|$)", "", i); S = collections.defaultdict(list)
    for p in P: S[stem(p.id)].append(p)
    for k, L in S.items():
        L.sort(key=lambda p: p.f)
        for a, b in zip(L, L[1:]):
            if b.f == "0" or a.t == "9" or b.f <= a.t: rows.append(f"{a.id} and {b.id}: both there on {max(a.f, b.f, FIRST)}")
            elif day(a.t, 1) != b.f: rows.append(f"{a.id} ends {a.t}, {b.id} starts {b.f}: gap")
    # held on some days only: something came before what carries it, or stayed after it left
    cuts = sorted({FIRST, LAST} | {p.f for p in P if p.f != "0"} | {day(p.t, 1) for p in P if p.t != "9"}); cuts = [c for c in cuts if FIRST <= c <= LAST]
    st = collections.defaultdict(dict)
    for c in cuts:
        s, g = support(P, C, c, tol)
        for i in s: st[i][c] = True
        for q in g:
            for i in q: st[i][c] = False
    late = collections.defaultdict(list)
    for i, d in st.items():
        if len(set(d.values())) == 2: late[tuple(c[5:] for c, v in d.items() if not v)].append(P[i].id)
    for d, ids in late.items(): rows.append(f"{short(grouped(ids)[0], 5)} ({len(ids)}): in the air only on {' '.join(d)}")
    res["dates"] = rows; head(f"DATES: {len(rows)} problems"); table(rows, n)
    ep = dict(epochs or []); ch = collections.defaultdict(lambda: ([], []))
    for p in P:
        if p.f != "0": ch[p.f][0].append(p.id)
        if p.t not in ("9", LAST): ch[day(p.t, 1)][1].append(p.id)
    print("  changes of the parts against the epochs in edits.json:")
    for d in sorted(set(ch) | set(ep)):
        a, b = ch[d]; print(f"   {d}  +{len(a)} -{len(b)}  {'epoch' if d in ep else 'NO EPOCH'}" + (f"  in: {short(grouped(a)[0], 3)}" if a else "") + (f"  out: {short(grouped(b)[0], 3)}" if b else "") + ("  (epoch without a change of the parts)" if not a and not b else ""))


def check_mass(P, n, res):
    rows = []; T = collections.defaultdict(lambda: [0, []])
    for p in P:
        for rx, a, b, what in WEIGH:
            m = re.match(rx, p.id)
            if m:
                arm = re.findall(r"_([A-D])$", p.id); k = (rx, (m.group(0) if rx[-1] != "$" or "(?" in rx else p.id) + (f"*_{arm[0]}" if arm else ""))
                if re.match(r"pf_|photo_nim", p.id): k = (rx, p.id)
                T[k][0] += p.p.get("kg") or 0; T[k][1] = (a, b, what); break
    for (rx, k), (kg, (a, b, what)) in T.items():
        if not a <= kg <= b: rows.append((max(kg / b, a / max(kg, 1e-6)), f"{k}: {kg:.1f} kg; {what} is {a} to {b} kg"))
    rows.sort(reverse=True); res["mass"] = [r[1] for r in rows]; head(f"MASS: {len(rows)} objects outside the plausible range"); table([r[1] for r in rows], n)
    solid = [(p.p["kg"], p.id) for p in P if p.p.get("group") in ("services", "readout", "furniture") and p.p.get("kg", 0) and p.p.get("density") is None and p.p.get("mass_kg") is None and p.vol > 2e5
             and (p.shape in ("box", "cyl", "prism") or (p.shape == "tube" and not p.p["r_in"]) or p.shape == "cone") and p.p.get("material") in ("Fe", "SS", "Al", "steel", "PE", "Cu")]
    if solid: res["solid"] = solid; print("  counted as solid metal or plastic, is that meant? " + short([f"{i} {k:.0f} kg" for k, i in sorted(solid, reverse=True)], 8))


def thickness(p):
    q = p.p
    if p.shape == "box": return min(q["size"])
    if p.shape == "prism": return min(q["h"], 2 * p.vol / q["h"] / sum(math.dist(a, b) for a, b in zip(q["poly"], q["poly"][1:] + q["poly"][:1])) if q["h"] and p.vol else 0)
    if p.shape == "tube": return min(q["h"], q["r_out"] - q["r_in"])
    if p.shape == "path": return q["r"] - q.get("r_in", 0)
    if p.shape == "cone": return min(q["h"], max(q["r1"] - q.get("r1_in", 0), q["r2"] - q.get("r2_in", 0)))
    return min(q["h"], q["r"])


def check_fields(P, n, res):
    head("FIELDS AND THICKNESS"); rows = []
    def line(t, L):
        if L: f, c = grouped(L); rows.append(f"{t}: {len(L)} parts ({short([x + (f' x{c[x]}' if c.get(x, 1) > 1 else '') for x in f], 7)})")
    own = lambda p: p.p.get("group") not in ("room", "building") and not p.id.startswith("fluka_")
    line("no density and no mass", [p.id for p in P if p.p.get("rho") is None and p.p.get("density") is None and p.p.get("mass_kg") is None and p.p.get("kg") is None])
    line("no volume", [p.id for p in P if p.vol <= 0]); line("no confidence", [p.id for p in P if not p.p.get("confidence")]); line("no source", [p.id for p in P if not p.p.get("source")])
    line("photo or guess without pos_err_mm", [p.id for p in P if own(p) and p.p.get("confidence") in ("photo", "guess") and p.p.get("pos_err_mm") is None])
    line("photo or guess without size_err_mm", [p.id for p in P if own(p) and p.p.get("confidence") in ("photo", "guess") and p.p.get("size_err_mm") is None])
    line("position error above 200 mm", [p.id for p in P if (p.p.get("pos_err_mm") or 0) > 200])
    line("size error larger than half the size", [p.id for p in P if p.p.get("size_err_mm") and p.p["size_err_mm"] > .5 * max(p.whi - p.wlo)])
    foil = {"mylar", "plastic", "gas_Ar", "He3"}
    line("metal or carbon thinner than 0.6 mm", [f"{p.id}" for p in P if thickness(p) < .6 and p.p.get("material") not in foil | {"FR4"} and not p.id.startswith("capsule")])
    line("foil thinner than 0.02 mm", [p.id for p in P if thickness(p) < .02])
    dens = {}
    try: sys.path[:0] = [str(H), str(Path.home() / "PycharmProjects/nTof_x17/ear2_room")]; from materials import MAT; dens = {k: v[1] for k, v in MAT.items()}
    except ImportError: pass
    line("denser than its material (stated mass in too small a shape)", [p.id for p in P if p.p.get("rho") and dens.get(p.p.get("material")) and p.p["rho"] > 1.1 * dens[p.p["material"]] and p.p["rho"] > .01])
    line("solid of less than 3 % of its density (air mostly)", [p.id for p in P if p.p.get("rho") and dens.get(p.p.get("material")) and p.p["rho"] < .03 * dens[p.p["material"]]])
    res["fields"] = rows; table(rows, n)


UVW = {"A": lambda v: (v[0], v[1], v[2]), "B": lambda v: (v[2], v[1], -v[0]), "C": lambda v: (-v[0], v[1], -v[2]), "D": lambda v: (-v[2], v[1], v[0])}
def check_symmetry(P, n, res):
    F = collections.defaultdict(dict)
    for p in P:
        for m in re.finditer(r"(?<=_)([A-Da-d])(?=_|$)", p.id):
            a = m.group(1).upper(); u = np.array(UVW[a](p.c))
            if p.shape == "path": break                         # cables are laid as they come
            if m.group(1).islower() and not re.match(r"photo_spill|bin_|arm_|cab_|frame_|hold_", p.id): continue
            F[re.sub(r"\d+(?=_|$)", "#", p.id[:m.start()] + "*" + p.id[m.end():])].setdefault(a, []).append((p, u, np.abs(UVW[a](p.whi - p.wlo)))); break
    G = {}                                                       # numbered parts: match by place, not by number
    for k, d in F.items():
        ref = max(d, key=lambda a: (len(d[a]), a == "A"))
        for a in d: d[a].sort(key=lambda q: q[0].id)
        for i in range(len(d[ref])): G[k + (f" {i + 1}" if len(d[ref]) > 1 else "")] = {ref: d[ref][i]}
        for a in d:
            if a == ref: continue
            cost = np.array([[np.abs(q[1] - r[1]).sum() + 3 * np.abs(q[2] - r[2]).sum() for r in d[ref]] for q in d[a]])
            for u, v in zip(*linear_sum_assignment(cost)): G[k + (f" {v + 1}" if len(d[ref]) > 1 else "")][a] = d[a][u]
    F = G
    rows, few = collections.defaultdict(list), collections.defaultdict(list)
    for k, d in F.items():
        if len(d) < 4: few[" ".join(sorted(d))].append(k.split(" ")[0]); continue
        lim = next(s[1:] for s in SPREAD if re.match(s[0], k)); sets = ["AD", "BC"] if re.search(r"(^|_)ls_", k) else ["ABCD"]     # cells of B and C stand, those of A and D lie
        for g in sets:
            U = np.array([d[a][1] for a in g]); Z = np.array([d[a][2] for a in g]); K = [d[a][0].p.get("kg") or 0 for a in g]; dt = {(d[a][0].f, d[a][0].t) for a in g}; sp = np.ptp(U, axis=0)
            tag = k if len(sets) == 1 else f"{k} ({g})"; ref = g[0]
            if (sp > lim).any(): rows["place"].append(f"{tag}: spread U,V,W {sp[0]:.0f},{sp[1]:.0f},{sp[2]:.0f} mm (" + "; ".join(f"{a} {d[a][1][0]:.0f},{d[a][1][1]:.0f},{d[a][1][2]:.0f}" for a in g) + ")")
            if np.ptp(Z, axis=0).max() > 1: rows["size"].append(f"{tag}: " + "; ".join(f"{a} {'x'.join(f'{v:.0f}' for v in d[a][2])}" for a in g))
            elif max(K) > 1.05 * min(K) + .001: rows["mass"].append(f"{tag}: " + ", ".join(f"{a} {v:.2f} kg" for a, v in zip(g, K)))
            if len(dt) > 1: rows["dates"].append(f"{tag}")
    for a, L in few.items(): rows["not on every arm"].append(f"only on {a}: " + short(sorted(set(L)), 9))
    tot = {a: sum(d[a][0].p.get("kg") or 0 for d in F.values() if a in d) for a in "ABCD"}; head("ARMS TURNED ONTO A: " + ", ".join(f"{a} {v:.1f} kg" for a, v in tot.items()) + "; differences beyond SETUP.md")
    for t, L in rows.items():
        if t == "dates": L = ["dates differ: " + short(sorted({x.split(" ")[0] for x in L}), 12)]
        res.setdefault("symmetry", {})[t] = L; print(f"  {t}: {len(L)}"); table(["  " + x for x in L], n)
    if not rows: print("  none")


# ---------------------------------------------------------------- self-test
def self_test():
    B = lambda i, size, pos, rot=None, **k: Part(dict(id=i, shape="box", size=size, pos=pos, rot=rot or [0, 0, 0], kg=1, **k)); bad = []
    def t(name, got, want, tol):
        ok = abs(got - want) <= tol; print(f"  {'ok  ' if ok else 'FAIL'} {name}: {got:.4g}, expected {want:.4g} +- {tol:.2g}"); ok or bad.append(name)
    a, b = B("a", [100, 100, 100], [0, 0, 0]), B("b", [100, 100, 100], [90, 0, 0])
    t("boxes, depth", -2 * meet(a, b)[0], 10, .1); t("boxes, volume", overlap_volume(a, b), 1e5, 2e3); t("boxes, clear by", clear_by(a, b)[0], 10, .4)
    t("boxes 7 mm apart", 2 * meet(a, B("b", [100] * 3, [107, 0, 0]))[0], 7, .1)
    a.straight = False; t("boxes, depth by the search", -2 * meet(a, b)[0], 10, .1); t("7 mm apart by the search", 2 * meet(a, B("b", [100] * 3, [107, 0, 0]))[0], 7, .1); a.straight = True
    s2 = 2**.5; c = B("c", [100] * 3, [50 + 50 * s2 - 10, 0, 0], [0, 45, 0])                                        # an edge 10 mm deep: triangle 10 x 20 / 2
    t("box turned 45 deg, clear by", clear_by(a, c)[0], 10, .4); t("box turned 45 deg, volume", overlap_volume(a, c), 1e4, 4e2); t("box turned 45 deg, ball", -2 * meet(a, c)[0], 20 / (1 + s2), .1)
    t("box turned 45 deg, 5 mm gap (corner to face)", 2 * meet(a, B("c", [100] * 3, [50 + 50 * s2 + 5, 0, 0], [0, 45, 0]))[0], 5, .1)
    cy = Part(dict(id="cy", shape="cyl", r=50, h=200, pos=[0, 0, 0])); cx = Part(dict(id="cx", shape="cyl", r=50, h=400, pos=[0, 0, 0], rot=[0, 0, 90]))
    t("crossed cylinders, volume 16 r^3/3", overlap_volume(cy, cx), 16 * 50**3 / 3, 1e4)
    tu = Part(dict(id="tu", shape="tube", r_in=60, r_out=70, h=200, pos=[0, 0, 0])); t("rod in a tube, gap", 2 * meet(cy, tu)[0], 10, .1)
    t("rod off axis in a tube, depth", -2 * meet(Part(dict(id="q", shape="cyl", r=50, h=100, pos=[14, 0, 0])), tu)[0], 4, .15)
    co = Part(dict(id="co", shape="cone", r1=100, r2=50, h=100, pos=[0, 50, 0])); t("cone, point on the slope", co.sd(np.array([[75., 50, 0], [0, 110, 0]]))[0], 0, 1e-6); t("cone on a box, gap", 2 * meet(co, B("u", [300, 20, 300], [0, -13, 0]))[0], 3, .1)
    pr = Part(dict(id="pr", shape="prism", poly=[[0, 0], [200, 0], [200, 200], [0, 200]], holes=[[[50, 50], [150, 50], [150, 150], [50, 150]]], h=40, pos=[0, 0, 0]))
    t("post in the hole of a prism, gap", 2 * meet(pr, B("p", [90, 400, 90], [100, 0, 100]))[0], 5, .1); t("wide post in the hole, volume", overlap_volume(pr, B("p", [110, 400, 100], [100, 0, 100])), 2 * 5 * 100 * 40, 1.5e3)
    pa = Part(dict(id="pa", shape="path", pts=[[0, 0, 0], [500, 0, 0], [500, 300, 0]], r=10, pos=[0, 0, 0])); t("hose 4 mm into a plate", clear_by(pa, B("pl", [600, 10, 600], [250, -11, 0]))[0], 4, .4)
    t("hose 4 mm into a plate, from the centre line", -2 * meet_path(pa, B("pl", [600, 10, 600], [250, -11, 0]), 5)[0], 4, .1); t("two hoses crossing 3 mm apart", 2 * meet_path(pa, Part(dict(id="pb", shape="path", pts=[[200, 28, -300], [200, 28, 300]], r=15, pos=[0, 0, 0])), 5)[0], 3, .05)
    t("hose ends flat", pa.sd(np.array([[-5., 0, 0]]))[0], 5, .01); f1, f2 = B("f", [500, .06, 500], [0, 0, 0]), B("g", [30, 200, 30], [0, 0, 0]); t("foil through a post, volume", overlap_volume(f1, f2), 54, 1)
    t("foil through a post, depth", -2 * meet(f1, f2)[0], .06, .005)
    fl = B("fluka_floor", [5000, 100, 5000], [0, -50, 0], material="concrete"); L = [fl, B("photo_table_1", [100, 100, 100], [0, 50, 0]), B("shelf", [100, 10, 100], [0, 104, 0]), B("lamp", [100, 100, 100], [0, 400, 0]), B("photo_white_tip", [400, 20, 50], [170, 119.5, 0])]
    C = pairs(L, 5); seen, g = support(L, C, "2026-07-20", 5); t("floating boxes found (the lamp)", sum(len(x) for x in g), 1, 0); t("it is the lamp", float(L[g[0][0]].id == "lamp"), 1, 0)
    t("lamp above the shelf", below(L[3], [L[0], L[1], L[2]])[0], 241, .5)
    import contextlib, io
    r = {}
    with contextlib.redirect_stdout(io.StringIO()): check_rest(L, C, ["2026-07-20"], 5, 9, r)
    t("one part tips (centre 120 mm out)", float([x["id"] for x in r["rest"]] == ["photo_white_tip"] and abs(int(re.findall(r"mass (\d+)", r["rest"][0]["problem"])[0]) - 120) < 4), 1, 0)
    # hall, dates, arms: one planted mistake each
    W = [B("fluka_wall_north", [100, 6000, 4000], [2050, 0, 0]), B("fluka_wall_south_w", [100, 6000, 4000], [-2050, 0, 0]), B("fluka_wall_west", [4000, 6000, 100], [0, 0, -2050]), B("fluka_wall_east", [4000, 6000, 100], [0, 0, 2050]),
         B("fluka_floor", [4000, 100, 4000], [0, -1550, 0]), Part(dict(id="fluka_roof", shape="prism", poly=[[-2000, -2000], [2000, -2000], [2000, 2000], [-2000, 2000]], h=100, pos=[0, 3000, 0]))]
    def quiet(f, *a):
        with contextlib.redirect_stdout(io.StringIO()): f(*a)
        return r
    t("a part 12 mm into the floor", float(quiet(check_room, W + [B("photo_x", [100] * 3, [0, -1462, 0]), B("photo_y", [100] * 3, [0, -1450, 500])], {}, 9, r)["hall"] == ["photo_x goes 12 mm beyond the floor face"]), 1, 0)
    D = [B("photo_a_old", [10] * 3, [0, 0, 0], date_to="2026-07-10"), B("photo_a_new", [10] * 3, [0, 0, 0], date_from="2026-07-12"), B("photo_b_july", [10] * 3, [0, 0, 0], date_to="2026-08-04"), B("photo_b_aug", [10] * 3, [0, 0, 0], date_from="2026-08-04")]
    d = [x for x in quiet(check_dates, D, {}, 5, 9, r, [])["dates"] if "photo_a_old ends" in x or "both there on 2026-08-04" in x]; t("a gap and a double in the dates", len(d), 2, 0)
    A = [B("frame_x_A", [50, 40, 30], [10, 0, 300]), B("frame_x_B", [30, 40, 50], [-300, 0, 10]), B("frame_x_C", [50, 40, 30], [-10, 0, -300]), B("frame_x_D", [30, 40, 50], [300, 20, -10])]
    t("arm D 20 mm too high", float("spread U,V,W 0,20,0" in quiet(check_symmetry, A, 9, r)["symmetry"]["place"][0]), 1, 0)
    return not bad


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); a.add_argument("parts", nargs="?", default=str(H / "out/parts_all.json"))
    a.add_argument("--day", nargs="+", default=DAYS); a.add_argument("--tol", type=float, default=5, help="gap that still counts as contact, mm"); a.add_argument("--eps", type=float, default=1, help="overlaps shallower than this are contact, mm")
    a.add_argument("--only", default="overlap,support,rest,room,dates,mass,symmetry,fields"); a.add_argument("--all", action="store_true"); a.add_argument("--json"); a.add_argument("--self-test", action="store_true")
    a.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 1), help="processes"); a = a.parse_args(); globals()["JOBS"] = a.jobs
    if a.self_test: sys.exit(0 if self_test() else 1)
    P, broken = [], []
    for p in json.loads(Path(a.parts).read_text()):
        try: P.append(Part(p))
        except (KeyError, ValueError, TypeError) as e: broken.append(f"{p.get('id')}: {type(e).__name__} {e}")
    for d in a.day: datetime.date.fromisoformat(d)
    n = 10**6 if a.all else 25; do = a.only.split(","); res = {}; epochs = []
    ed = next((p for p in (H / "edits.json", Path(a.parts).resolve().parents[1] / "edits.json", Path.home() / "PycharmProjects/nTof_x17/ear2_room/edits.json") if p.exists()), None)
    if ed: epochs = json.loads(ed.read_text()).get("epochs", [])
    print(f"{a.parts}: {len(P)} parts; on " + ", ".join(f"{d[5:]} {sum(p.on(d) for p in P)}" for d in a.day)); broken and print("  cannot read: " + "; ".join(broken))
    global CARRY
    if not a.all: CARRY += ("fluka_", "plan_")                   # their own contacts are not looked at
    C = pairs(P, a.tol, a.all) if {"overlap", "support", "rest", "dates"} & set(do) else {}
    if "overlap" in do: check_overlap(P, C, a.day, n, res, a.eps)
    if "support" in do: check_support(P, C, a.day, a.tol, n, res); check_setup_stands(P, C, a.day, a.tol, res)
    if "rest" in do: check_rest(P, C, a.day, a.tol, n, res)
    if "room" in do: check_room(P, C, n, res)
    if "dates" in do: check_dates(P, C, a.tol, n, res, epochs)
    if "mass" in do: check_mass(P, n, res)
    if "symmetry" in do: check_symmetry(P, n, res)
    if "fields" in do: check_fields(P, n, res)
    if a.json: Path(a.json).write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__": main()
