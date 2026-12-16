"""Sheet resistance of the resistive paste: Stephan's probe (June 2026) against our RC fit, side by side.

Probe. The notebook number N is in MOhm/sq (Dylan, 2026-12-16), i.e. (meter reading) x 40/20. Two limits for the excess
of the reference sheet (13.x read for 10.16 kOhm/sq):
  contact resistance (a fixed few kOhm, negligible at MOhm):  rho = N * coverage * 20/gap,  gap 19 +- 1 mm
  a scale error of the probe (absorbs the gap too):           rho = N * coverage * 10.16/13.x
The truth is taken anywhere between them with equal weight.
RC fit. sigma_y^2 grows as 2 D t along the strips (rc_D_y of pass 1); rho = D(1 MOhm/sq) / D, with D(1 MOhm/sq) from the
response solver for the production insulator. Writes rhos_compare.json and rhos_compare.png."""
import json
from pathlib import Path
import numpy as np
rng = np.random.default_rng(1); n = 400_000
u = lambda a, b: rng.uniform(a, b, n)
COV = 0.486 / 0.780
cover = COV * (1 + .01 * rng.standard_normal(n)) * (1 + .02 * rng.standard_normal(n))     # strip geometry; +-1 strip of 51
gap, ref, mix = u(18, 20), u(13.0, 13.9), u(0, 1)
corr = cover * ((1 - mix) * 20 / gap + mix * 10.16 / ref)
CLO, CHI = COV * 10.16 / 13.9, COV * 20 / 18
print(f"notebook -> paste: x {corr.mean():.3f} +- {corr.std():.3f} ({corr.std()/corr.mean():.0%}), limits {CLO:.2f}-{CHI:.2f}")

# notebook mean, spread over the points (1 sigma), number of points, lowest and highest point
probe = {"PCB 4": (3.07, .65, 9, 1.8, 3.9), "PCB 6": (3.0, .5, 9, 2.5, 3.5), "PCB 2": (4.0, .5, 1, 3.5, 4.5),
         "PCB 4 (before sanding)": (2.5, .5, 9, 2.0, 3.0), "PCB 1 (before sanding)": (4.5, .5, 9, 4.0, 5.0)}
out = {"factor": [corr.mean(), corr.std(), CLO, CHI], "probe": {}, "rc": {}}
tot = []
for k, (m, s, pts, lo, hi) in probe.items():
    N = m + np.hypot(s / np.sqrt(pts), .5 / np.sqrt(12)) * rng.standard_normal(n)         # + rounding of the notebook
    r = N * corr
    out["probe"][k] = dict(mean=r.mean(), sd=r.std(), lo=lo * CLO, hi=hi * CHI)
    if "before" not in k: tot.append(r)
tot = np.mean(tot, 0)
out["probe_mean"] = [tot.mean(), tot.std()]

# rc_D_y in 1e-4 mm2/ns: the pass-1 value, and the lowest/highest of the fits on record (CHECKS_2026-10-23, FINDINGS 27-28,
# PASS1_STATUS). Chamber E has the H4 beam value (2.2 +- 10 %); its bench fits give 3.0-5.5.
rc = {"B": (5.1, 4.2, 5.3), "A": (3.8, 2.8, 4.0), "C": (4.6, 3.5, 7.9), "D": (6.8, 5.6, 8.0), "E (beam)": (2.2, 1.94, 2.42),
      "E (bench)": (4.1, 3.0, 5.5)}
D1, D1LO, D1HI = 14.0, 12.0, 15.2                # 1e-4 mm2/ns at 1 MOhm/sq: central, thin, thick insulator (W1)
d1 = rng.triangular(D1LO, D1, D1HI, n) * u(1.0, 1.07)                                     # W2 kernels spread 7 % faster
print(f"D(1 MOhm/sq) = {d1.mean():.1f} +- {d1.std():.1f} e-4 mm2/ns")
for k, (c, lo, hi) in rc.items():
    rel = .10 if k == "E (beam)" else max(.20, (hi - lo) / np.sqrt(12) / c)
    r = d1 / c / np.exp(rel * rng.standard_normal(n))
    q = np.percentile(r, [16, 50, 84])
    out["rc"][k] = dict(mean=q[1], sd=(q[2] - q[0]) / 2, lo=D1LO / hi, hi=D1HI * 1.07 / lo)
ABCD = [out["rc"][k]["mean"] for k in "ABCD"]
out["rc_ABCD"] = [np.mean(ABCD), np.std(ABCD, ddof=1)]
out["rc_all"] = [np.mean(ABCD + [out["rc"]["E (beam)"]["mean"]])]
for s in ("probe", "rc"):
    for k, v in out[s].items(): print(f"{s:5s} {k:24s} {v['mean']:.2f} +- {v['sd']:.2f}   range {v['lo']:.1f}-{v['hi']:.1f}")
print("probe, mean of the three sanded boards", np.round(out["probe_mean"], 2))
print("RC fit, A-D mean and chamber scatter", np.round(out["rc_ABCD"], 2), " with E(beam)", np.round(out["rc_all"], 2))
here = Path(__file__); here.with_suffix(".json").write_text(json.dumps(out, indent=1, default=float))

import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 11, "font.family": "DejaVu Sans"})
fig, ax = plt.subplots(figsize=(8.4, 5.0), dpi=160)
INK, MUTED = "#0b0b0b", "#52514e"; y = 0; yt, yl = [], []
for s, col, order, head in (("probe", "#257de0", list(probe), "Probe on the boards (Stephan, June 2026)"),
                            ("rc", "#f47230", ["A", "B", "C", "D", "E (beam)", "E (bench)"], "RC fit on the chambers (pass 1)")):
    ax.text(0.1, y, head, color=INK, weight="bold", va="center"); y += 1
    for k in order:
        v = out[s][k]; sec = "before" in k or "bench" in k
        ax.plot([v["lo"], v["hi"]], [y, y], color=col, lw=1.5, alpha=.55, solid_capstyle="round")
        ax.plot([v["mean"] - v["sd"], v["mean"] + v["sd"]], [y, y], color=col, lw=5, solid_capstyle="round")
        ax.plot(v["mean"], y, "o", ms=9, mfc="white" if sec else col, mec=col if sec else "white", mew=1.8, zorder=3)
        ax.text(9.9, y, f"{v['mean']:.1f} ± {v['sd']:.1f}", ha="right", va="center", color=INK)
        yt.append(y); yl.append(k if s == "probe" else "Chamber " + k); y += 1
    y += .4
ax.set(yticks=yt, yticklabels=yl, ylim=(y - .3, -.7), xlim=(0, 10), xlabel="Sheet resistance of the paste (MΩ/□)")
ax.tick_params(axis="y", length=0, colors=INK); ax.tick_params(axis="x", colors=MUTED)
ax.grid(axis="x", color="#e1e0d9", lw=.8); ax.set_axisbelow(True)
for sp in ("top", "right", "left"): ax.spines[sp].set_visible(False)
fig.text(.99, .01, "thick: 1σ, thin: full range of the unknowns, open: before sanding / superseded fit", ha="right", fontsize=8.5, color=MUTED)
fig.tight_layout(rect=(0, .03, 1, 1)); fig.savefig(here.with_suffix(".png"))
