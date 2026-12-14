#!/usr/bin/env python3
"""pedestal_check.py -- does the measured DREAM pedestal noise say anything about the input capacitance of a strip?

Data (existing, no new measurement):
  * the per-chip residual noise of the 56 n_TOF pedestals (ntof_pedestal_qa, exported to the site JSON
    dylan-cern-site/data/x17-pedestals.json, grids.res: 64 chips x 56 acquisitions, median over each chip's 64
    channels of the channel noise after the chip common mode is subtracted, in ADC);
  * four episodes in which connector 8 (chip 7, channels 448-511) of one FEU was electrically disconnected from the
    chamber. Those 64 inputs then see no strip.
DREAM noise model: the TWEPP 2014 poster (Flouzat et al.), fit to measured ENC:
  ENC^2 = alpha^2 (C0 + C)^2 / tp + gamma^2 (C0 + C)^2 + beta^2 tp + ENC_2nd^2
  alpha = 120 e ns^1/2 / pF, gamma = 2 e/pF, C0 = 30 pF, beta = 25 e / ns^1/2 x (range / 100 fC)^1/2 (5 us CSA decay),
  ENC_2nd = 390 e x (range / 100 fC).  n_TOF: 600 fC range, 180 ns peaking (all 56 pedestal configurations).
ADC scale: nominal 4096 ADC / 600 fC (ntof_gamma_flash/abs_gain/FINDINGS.md), i.e. 914 e per ADC.

Usage: python pedestal_check.py [site json] > pedestal_check.txt
"""
import json, os, sys
import numpy as np

SITE = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/PycharmProjects/dylan-cern-site/data/x17-pedestals.json")
E_PER_ADC = 600e-15 / 4096 / 1.602176634e-19        # 914 e per ADC count, nominal
RANGE, TP = 600.0, 180.0


def enc(C, rng=RANGE, tp=TP, alpha=120.0, gamma=2.0, C0=30.0, beta100=25.0, enc2_100=390.0):
    beta = beta100 * np.sqrt(rng / 100.0); e2 = enc2_100 * rng / 100.0
    return np.sqrt((alpha ** 2 / tp + gamma ** 2) * (C0 + C) ** 2 + beta ** 2 * tp + e2 ** 2)


def c_from_ratio(r, c_off=0.0):
    """Input capacitance C whose ENC is r times the ENC at C = c_off (gain-free)."""
    Cs = np.linspace(0, 1500, 150001)
    return float(np.interp(r * enc(c_off), enc(Cs), Cs))


def c_from_abs(e):
    Cs = np.linspace(0, 1500, 150001)
    return float(np.interp(e, enc(Cs), Cs))


d = json.load(open(SITE))
st = d["stamps"]; g = np.array(d["grids"]["res"]["values"], float)
labels = ["Ax", "Ay", "Bx", "By", "Cx", "Cy", "Dx", "Dy"]
# epochs of the DREAM clock (ntof_pedestal_qa): 4/2 until 07-07, 6/6 until 07-23 13:26, then 4/6 (noisy)
def epoch(s):
    return "4/2" if s < "2026-07-07" else ("6/6" if s < "2026-07-23T13:26" else "4/6")

print("DREAM ENC model at 600 fC, 180 ns (TWEPP 2014 parametrisation):")
for C in (0, 50, 100, 150, 200, 250, 300, 400):
    print(f"  C = {C:4d} pF   ENC = {enc(C):6.0f} e  = {enc(C) / E_PER_ADC:5.2f} ADC (nominal scale)")
print(f"  slope near 200 pF: {(enc(210) - enc(190)) / 20:.2f} e/pF")
print()

# disconnected chips: chip 7 whose residual drops below 0.8 x the median of chips 0-6 with its common mode < 5 ADC
cm = np.array(d["grids"]["cm"]["values"], float)
rows = []
for k, lab in enumerate(labels):
    for j, s in enumerate(st):
        r = g[k * 8:(k + 1) * 8, j]; c = cm[k * 8:(k + 1) * 8, j]
        rows.append(dict(lab=lab, s=s, ep=epoch(s), others=np.nanmedian(r[:7]), chip7=r[7], cm7=c[7],
                         cm_others=np.nanmedian(c[:7]), disc=bool(c[7] < 5 and np.nanmedian(c[:7]) > 10)))
print("Disconnected chip 7 (common mode < 5 ADC while its neighbours carry > 10 ADC):")
print(f"  {'FEU':4s} {'pedestal':17s} {'clock':5s} {'chip7 res':>9s} {'chips0-6 res':>12s}")
for r in rows:
    if r["disc"]:
        print(f"  {r['lab']:4s} {r['s']:17s} {r['ep']:5s} {r['chip7']:9.2f} {r['others']:12.2f}")
print()
print("Summary per clock epoch (median over acquisitions):")
for ep in ("4/2", "6/6", "4/6"):
    dis = [r["chip7"] for r in rows if r["disc"] and r["ep"] == ep]
    # connected reference: chips 0-6 of chambers A and C (quiet common mode), outside chamber A's 21-27 July excursion
    con = [r["others"] for r in rows if r["ep"] == ep and r["lab"] in ("Ax", "Ay", "Cx", "Cy")
           and not ("2026-07-21T12" <= r["s"] <= "2026-07-27T11:30" and r["lab"].startswith("A"))]
    if not dis:
        print(f"  {ep}: no disconnected episode"); continue
    d0, c1 = np.median(dis), np.median(con)
    ratio = c1 / d0
    print(f"  {ep}: disconnected {d0:.2f} ADC ({d0 * E_PER_ADC:.0f} e nominal), connected A/C {c1:.2f} ADC "
          f"({c1 * E_PER_ADC:.0f} e), ratio {ratio:.2f}, quadrature difference {np.sqrt(max(c1**2 - d0**2, 0)):.2f} ADC")
    if ep != "4/6":
        print(f"       if the disconnected input has C = 0:  C(connected) from the ratio = {c_from_ratio(ratio):.0f} pF; "
              f"from the absolute noise = {c_from_abs(c1 * E_PER_ADC):.0f} pF (nominal scale), "
              f"{c_from_abs(c1 * E_PER_ADC * 1.15):.0f} pF (scale +15 %), {c_from_abs(c1 * E_PER_ADC * 0.85):.0f} pF (-15 %)")
        print(f"       model ENC at C = 0: {enc(0):.0f} e = {enc(0) / E_PER_ADC:.2f} ADC (measured disconnected {d0:.2f})")
print()
print("Bench, 2026-10-05, FEUs with no chamber, clock 4/2 (dream-pedestal-check-2026-10-05): median sub sigma 2.42-2.50 ADC")
