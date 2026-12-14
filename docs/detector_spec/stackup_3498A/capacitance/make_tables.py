#!/usr/bin/env python3
"""make_tables.py -- collate the cap_stack.py runs into results.json and the markdown tables of REPORT.md.

Usage: python make_tables.py runs/runA.json runs/runB.json runs/conv.json > tables.md      (writes results.json next to this file)
Per-strip values in pF: one comb of 256 pads over 399.36 mm.  "L5" = column combs (bus along y, parallel to the
resistive strips), "L6" = row combs (bus along x, across the resistive strips).
"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R = {}
for f in sys.argv[1:]:
    R.update(json.load(open(f)))
OLD_NOTE = os.path.join(HERE, "../../../../papers/paper2/hits_daq/coupling/physics/cap3d.json")
old = json.load(open(OLD_NOTE))


def g(key, view, q, kind="grounded_ESL"):
    r = R.get(key)
    if r is None or kind not in r:
        return float("nan")
    return r[kind][view].get(q, float("nan"))


def fmt(x, d=1):
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"


L5, L6 = "L5 column comb", "L6 row comb"
out = {"cap3d_note": {}, "cases": {}}
# the note's own numbers (cap3d.json): column comb A (on L6 there), totals, C_is = C_AD/2, cross = C_AB + C_AC
for k, M in old.items():
    M = np.array(M)
    out["cap3d_note"][k] = dict(C_total=M[0, 0], C_is=-M[0, 3] / 2, C_other_view=-(M[0, 1] + M[0, 2]),
                                C_to_ESL_above=(-M[0, 4] if M.shape[0] > 4 else None))
for k, r in R.items():
    if k.startswith("legacy"):
        continue
    out["cases"][k] = {kk: r[kk] for kk in ("grounded_ESL", "floating_ESL", "ESL_image", "dx", "npad") if kk in r}
    C = np.array(r["C_cell_F"]) * 1e12
    names = r["names"]
    if "C0" in names and "R0" in names:
        out["cases"][k]["C_per_crossing_pF"] = round(float(-C[names.index("C0"), names.index("R0")]), 4)
json.dump(out, open(os.path.join(HERE, "results.json"), "w"), indent=1)

K = lambda c: f"{c}@dx20_n4"
print("### Table 1. Per strip, no resistive strips (they are left out), in pF\n")
print("| stack | view | total | to all other-view strips | to one same-view neighbour | to the second neighbour | to ground (mesh, back) |")
print("|---|---|---|---|---|---|---|")
n = out["cap3d_note"]
print(f"| cap3d note, 264 µm, L7 ground | column comb (on L6 there) | {n['base_noESL_L7gnd']['C_total']:.1f} | "
      f"{n['base_noESL_L7gnd']['C_other_view']:.1f} | {n['base_noESL_L7gnd']['C_is']:.1f} | – | – |")
print(f"| cap3d note, 264 µm, no L7 | column comb (on L6 there) | {n['noESL_noL7']['C_total']:.1f} | "
      f"{n['noESL_noL7']['C_other_view']:.1f} | {n['noESL_noL7']['C_is']:.1f} | – | – |")
rows = [("old_gerber_L7gnd", "rebuilt, old stack, L7 ground"), ("old_gerber_noL7", "rebuilt, old stack, no L7"),
        ("prod_bare", "production, copper of zero thickness, no vias, no L7 lands"),
        ("prod_cu", "production, + copper thickness"), ("prod_cu_vias", "production, + via barrels"),
        ("prod_full", "**production, + L7 lands (full), nominal ε**"),
        ("prod_full_lo", "production full, low ε"), ("prod_full_hi", "production full, high ε"),
        ("prod_full_t208", "production full, 20.8 µm prepreg over the pads"),
        ("prod_full_neumann", "production full, no ground behind the board"),
        ("prod_full_backgnd", "production full, ground against the back face (extreme)")]
for key, lab in rows:
    for v in (L5, L6):
        print(f"| {lab} | {v[:2]} | {fmt(g(K(key), v, 'C_total'))} | {fmt(g(K(key), v, 'C_other_view'))} | "
              f"{fmt(g(K(key), v, 'C_nb1_each'))} | {fmt(g(K(key), v, 'C_nb2_each'), 2)} | {fmt(g(K(key), v, 'C_to_ground'))} |")
print()
print("### Table 2. Per strip, with the resistive strips, in pF\n")
print("| stack | resistive strips | view | total, resistive strips grounded | total, floating | to the resistive strips | "
      "to the strip above (L5 only) | to other view, floating | to one neighbour, floating | image on pads |")
print("|---|---|---|---|---|---|---|---|---|---|")
print(f"| cap3d note, 264 µm, L7 ground | aligned | column comb (L6 there) | {n['ESLfloat_aligned']['C_total']:.1f} | – | – | "
      f"{n['ESLfloat_aligned']['C_to_ESL_above']:.1f} | – | – | 0.87 |")
rows = [("old_gerber_esl_aligned_L7gnd", "rebuilt, old stack, L7 ground", "aligned"),
        ("old_gerber_esl_straddle_L7gnd", "rebuilt, old stack, L7 ground", "straddling"),
        ("prod_esl_aligned", "**production, nominal ε**", "aligned"),
        ("prod_esl_straddle", "production, nominal ε", "straddling"),
        ("prod_esl_aligned_lo", "production, low ε", "aligned"),
        ("prod_esl_aligned_t208_hi", "production, high ε, 20.8 µm prepreg", "aligned")]
for key, lab, ph in rows:
    img = R.get(K(key), {}).get("ESL_image", {}).get("on_pads_total", float("nan"))
    for v in (L5, L6):
        print(f"| {lab} | {ph} | {v[:2]} | {fmt(g(K(key), v, 'C_total'))} | {fmt(g(K(key), v, 'C_total', 'floating_ESL'))} | "
              f"{fmt(g(K(key), v, 'C_to_ESL'))} | {fmt(g(K(key), v, 'C_to_ESL_above'))} | "
              f"{fmt(g(K(key), v, 'C_other_view', 'floating_ESL'))} | {fmt(g(K(key), v, 'C_nb1_each', 'floating_ESL'))} | "
              f"{fmt(img, 3)} |")
print()
print("### Image of one resistive strip on the pads (fraction of its charge), aligned\n")
for key in ("old_gerber_esl_aligned_L7gnd", "prod_esl_aligned", "prod_esl_aligned_lo", "prod_esl_aligned_t208_hi",
            "prod_esl_straddle", "old_gerber_esl_straddle_L7gnd"):
    im = R.get(K(key), {}).get("ESL_image")
    if im:
        big = {a: b for a, b in im["per_conductor"].items() if abs(b) > 0.003}
        print(f"- {key}: total on pads {im['on_pads_total']}, to the other resistive strips {im['to_other_ESL']}, per comb {big}")
print()
print("### Coupling between one column comb and one row comb at their crossing (pF per crossing)\n")
for key in ("old_gerber_L7gnd", "old_gerber_noL7", "prod_full", "prod_full_hi"):
    if K(key) in out["cases"]:
        c = out["cases"][K(key)].get("C_per_crossing_pF")
        print(f"- {key}: {c} pF, i.e. {100 * c / g(K(key), L5, 'C_total'):.2f} % of a strip's total")
print()
conv = {k: r for k, r in R.items() if "_n2" in k}
if conv:
    print("### Grid check, 2 x 2 cell (neighbours ±1 merged, value per side)\n")
    print("| case | dx [µm] | L5 total | L6 total | other view | L5 neighbour | L6 neighbour |")
    print("|---|---|---|---|---|---|---|")
    for k in sorted(conv, key=lambda s: (s.split("@")[0], -float(s.split("@dx")[1].split("_")[0]))):
        r = conv[k]
        print(f"| {k.split('@')[0]} | {r['dx'] * 1e6:.0f} | {g(k, L5, 'C_total'):.1f} | {g(k, L6, 'C_total'):.1f} | "
              f"{g(k, L5, 'C_other_view'):.1f} | {g(k, L5, 'C_nb1_each'):.2f} | {g(k, L6, 'C_nb1_each'):.2f} |")
