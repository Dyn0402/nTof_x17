"""Sheet resistance of the resistive paste: Stephan's probe (June 2026) against our RC fit, side by side.

Probe. The notebook numbers are direct multimeter readings in ohms (Stephan, 2026-12-16), so for strips lying across the bars
  R = (rho / coverage) * (gap + 2 x) / W,   x = L_T coth(bar / L_T),   L_T^2 = rho_c / rho
where x is the extra length that the contact resistance adds under each bar (transfer-length model). The reference sheet
(10.16 kOhm/sq, read 13.x kOhm, at most 5.2 expected) fixes the specific contact resistance rho_c of the fabric on that sheet.
On the paste it is not known: we take 0.1 to 100 times the reference value, flat in the logarithm. The uncertainty
of a board also contains the rms over its points and the rounding of the notebook.
RC fit. sigma_y^2 grows as 2 D t along the strips (rc_D_y of pass 1); rho = D(1 MOhm/sq) / D, with D(1 MOhm/sq) from the
response solver for the production insulator. Writes rhos_compare.json and rhos_compare.png."""
import json
from pathlib import Path
import numpy as np
rng = np.random.default_rng(1); n = 400_000
u = lambda a, b: rng.uniform(a, b, n)
COV = 0.486 / 0.780
W, BAR = 40.0, 8.0                                                                        # mm
cover = COV * (1 + .01 * rng.standard_normal(n)) * (1 + .02 * rng.standard_normal(n))     # strip geometry; +-1 strip of 51
gap = u(18, 20)
ext = lambda LT: LT / np.tanh(BAR / LT)
# reference sheet cut to the probe or wider (squares 0.51 to 0.30, probe_geometry.py); wider = same extra kOhm, approx.
extra = u(13.0, 13.9) - 10.16 * u(.30, .51)                                               # kOhm of contact, two bars
grid = np.geomspace(.01, 200, 4000)                                                       # L_T, mm
LT_ref = np.interp(extra * W / 10.16 / 2, ext(grid), grid)
rhoc_ref = 10.16e-3 * LT_ref ** 2                                                         # MOhm mm2
print("contact resistance of the reference check: %.1f-%.1f kOhm, rho_c %.0f-%.0f kOhm cm2" % (extra.min(), extra.max(),
      *(np.percentile(rhoc_ref, [1, 99]) * 1e3 / 100)))


def paste(R, c, g, rhoc):
    """Solve R = rho/c (g + 2x)/W for rho by iteration."""
    rho = R * c * W / g
    for _ in range(60):
        rho = .5 * rho + .5 * R * c * W / (g + 2 * ext(np.sqrt(rhoc / rho)))
    return rho


scale = 10 ** u(-1, 2)

# notebook mean, spread over the points (1 sigma), number of points, lowest and highest point
probe = {"PCB 4": (3.07, .65, 9, 1.8, 3.9), "PCB 6": (3.0, .5, 9, 2.5, 3.5), "PCB 2": (4.0, .5, 1, 3.5, 4.5),
         "PCB 4 (before sanding)": (2.5, .5, 9, 2.0, 3.0), "PCB 1 (before sanding)": (4.5, .5, 9, 4.0, 5.0)}
out = {"probe": {}, "rc": {}}
tot = []
for k, (m, s, pts, lo, hi) in probe.items():
    N = np.clip(m + np.hypot(s, .5 / np.sqrt(12)) * rng.standard_normal(n), .3, None)      # rms over the points + rounding
    r = paste(N, cover, gap, rhoc_ref * scale)
    sysm = paste(m, cover, gap, rhoc_ref * scale)
    q = np.percentile(r, [16, 50, 84])
    # central value = the conversion of the board's mean reading (the estimator the mean of the sanded boards uses);
    # the uncertainty = the 68 % width with the spread over the points, the rounding and the conversion (2026-12-17:
    # the median of r sat ~5 % below the converted mean reading, so the table and the board mean disagreed)
    out["probe"][k] = dict(mean=np.median(sysm), sd=(q[2] - q[0]) / 2, lo=np.percentile(paste(lo, cover, gap, rhoc_ref * scale), 1),
                           hi=np.percentile(paste(hi, cover, gap, rhoc_ref * scale), 99), sys=sysm.std(),
                           scale_error=m * COV * 10.16 / 13.45)
    print(f"{k:24s} factor {np.median(sysm)/m:.2f} +- {sysm.std()/m:.2f}; no contact R {m*COV*W/19:.2f}; scale error {m*COV*10.16/13.45:.2f}")
    if "before" not in k: tot.append(sysm)
tot = np.array(tot)
out["probe_mean"] = [np.median(tot.mean(0)), np.hypot(tot.mean(0).std(), np.median(tot, 1).std(ddof=1) / np.sqrt(3))]
out["probe_board_scatter"] = np.median(tot, 1).std(ddof=1)

# rc_D_y in 1e-4 mm2/ns: the pass-1 value, and the lowest/highest of the fits on record (CHECKS_2026-10-23, FINDINGS 27-28,
# PASS1_STATUS). Chamber E has the H4 beam value (2.2 +- 10 %); its bench value is the joint X+Y fit, 2.6 (2.2-3.0).
rc = {"B": (5.1, 4.2, 5.3), "A": (3.8, 2.8, 4.0), "C": (4.6, 3.5, 7.9), "D": (6.8, 5.6, 8.0), "E (beam)": (2.2, 1.94, 2.42),
      "E (bench)": (2.6, 2.2, 3.0)}   # joint X+Y fit (diffusion in the gas measured on X), sheet_resistance_2026-12-16/README.md
# 1e-4 mm2/ns at 1 MOhm/sq: central, thin, thick insulator (W1). Scaled by 13.9/14.2 on 2026-12-17: the mean conversion
# with the strips as built (486 on 780 um, k_486.py) is 13.9, against 14.2 with the 550/800 um strips.
D1, D1LO, D1HI = (np.array([14.0, 12.0, 15.2]) * 13.9 / 14.2).tolist()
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
