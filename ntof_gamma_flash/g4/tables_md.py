#!/usr/bin/env python3
"""Render results/response_summary.json as Markdown tables (results/tables.md)."""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
S = json.load(open(HERE / "results/response_summary.json"))
ARM = ["D", "B", "A", "C"]


def f(x, e=None):
    if x is None or not np.isfinite(x):
        return "–"
    if x == 0:
        return "0"
    s = f"{x:.3g}" if abs(x) >= 1e-3 else f"{x:.2e}"
    if e is not None and np.isfinite(e) and x > 0:
        s += f" ± {e/x*100:.0f}%"
    return s


def order(c):
    o = S[c]["run"]
    g = {"beam": 0, "halo": 1, "iso": 2}[o["geom"]]
    p = ["gamma", "neutron", "e-", "e+", "mu-", "proton", "pi-"].index(o["particle"])
    return (g, o["target"] != "capsule", p, o["E_MeV"])


cases = sorted(S, key=order)
L = []
L.append("### Drift-gas primary electrons (W = 26 eV) per source particle\n")
L.append("Beam: per beam particle. Halo / iso: per source particle and per unit fluence "
         "(electrons per particle/cm²). 'mean' = mean per chamber over the four; ± = statistical.\n")
L.append("| case | N | mean/chamber | D | B | A | C | mean per fluence [e cm²] | ⟨Q²⟩/⟨Q⟩ chamber |")
L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
for c in cases:
    o = S[c]
    pf = f(o.get("q_e_mean4_per_fluence"), o.get("q_e_mean4_per_fluence_err")) if "q_e_mean4_per_fluence" in o else ""
    cq = np.nanmean([x for x in o["chamber_q2_over_q"] if x is not None and np.isfinite(x)] or [np.nan])
    L.append(f"| {c} | {o['nEvents']:.2g} | {f(o['q_e_mean4'], o['q_e_mean4_err'])} | "
             + " | ".join(f(o['q_e'][a]) for a in range(4)) + f" | {pf} | {f(cq)} |")

L.append("\n### Scintillator energy per source particle (mean over arms) and ratio to the drift-gas energy\n")
L.append("| case | gas [eV] | SiPM wall [eV] | plastics [eV] | liquid [eV] | wall/gas | plastics/gas | liquid/gas |")
L.append("|---|---:|---:|---:|---:|---:|---:|---:|")
for c in cases:
    o = S[c]
    g = np.mean(o["drift_eV"])
    s = [np.mean(o[k + "_eV"]) for k in ("sipm", "back", "liq")]
    L.append(f"| {c} | {f(g)} | " + " | ".join(f(x) for x in s) + " | "
             + " | ".join(f(x / g) if g > 0 else "–" for x in s) + " |")

L.append("\n### Breakdown of the drift-gas charge (4 arms; top entries)\n")
L.append("| case | by species | by birth volume | by creator process |")
L.append("|---|---|---|---|")
for c in cases:
    o = S[c]
    def top(d, n=3):
        return ", ".join(f"{k} {v*100:.0f}%" for k, v in list(d.items())[:n] if v >= 0.02)
    L.append(f"| {c} | {top(o['by_species'])} | {top(o['by_origin'])} | {top(o['by_proc'])} |")

L.append("\n### Strip bands (1.56 mm): ⟨q⟩ per source particle and ⟨q²⟩/⟨q⟩ [electrons], 4 arms pooled\n")
L.append("V band = 1.56 mm in v (along the beam) spanning all u; U band = 1.56 mm in u spanning all v. "
         "Centre = |pos| < 1.6 mm; edge = v ≈ ±170 mm / u ≈ ±190 mm.\n")
L.append("| case | V centre ⟨q⟩ | V centre q²/q | V edge ⟨q⟩ | V edge q²/q | U centre ⟨q⟩ | U centre q²/q | U edge ⟨q⟩ | U edge q²/q | all V bands q²/q | all U bands q²/q |")
L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
for c in cases:
    o = S[c]
    row = []
    for ax in ("V", "U"):
        for wh in ("centre", "edge"):
            row += [f(float(np.mean(o[f"band{ax}_{wh}_q"]))), f(o[f"band{ax}_{wh}_q2_over_q_all"])]
    row += [f(o["bandV_active_q2_over_q_all"]), f(o["bandU_active_q2_over_q_all"])]
    L.append(f"| {c} | " + " | ".join(row) + " |")

L.append("\n### Time structure of the drift-gas charge (fraction per t_rel window)\n")
L.append("| case | <10 ns | 10–100 ns | 0.1–1 µs | 1–10 µs | 10 µs–1 ms | 1–100 ms |")
L.append("|---|---:|---:|---:|---:|---:|---:|")
for c in cases:
    L.append(f"| {c} | " + " | ".join(f"{x*100:.1f}%" for x in S[c]["time_frac"]) + " |")

(HERE / "results/tables.md").write_text("\n".join(L) + "\n")
print("wrote results/tables.md")
