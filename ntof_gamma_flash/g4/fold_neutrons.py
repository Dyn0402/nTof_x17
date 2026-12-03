#!/usr/bin/env python3
"""First rough fold: in-beam fast neutrons (Phase-4 EAR2 evaluated flux) x the
Geant4 response (results/response_summary.json, beam_<target>_n_<T>MeV).

Flux: data/Final_evaluated_flux_Phase4_EAR2.root, h_flux_ear2 = E dN/dE per pulse
(100 bins per decade, 1 meV - 1 GeV), neutrons in the whole beam at the sample
position (not per cm²), per nominal pulse.  The n_TOF convention (and the Phase-3
file's stated normalisation) is 7e12 protons per pulse; the Phase-4 file itself
does not state it.  Dedicated pulse = 8.5e12 protons -> x 8.5/7.

Response between the simulated energies: log-log interpolation of electrons per
chamber per neutron; below the lowest point (0.1 MeV) nothing is folded; there is
no flux above 1 GeV.  Writes results/neutron_fold.json and prints a table.
"""
import json
from pathlib import Path

import numpy as np
import uproot

HERE = Path(__file__).resolve().parent
FLUX = Path.home() / "CLionProjects/MX17_Full_Geant_gflash/data/Final_evaluated_flux_Phase4_EAR2.root"
PPP_FILE, PPP_DEDICATED = 7e12, 8.5e12


def main():
    S = json.load(open(HERE / "results/response_summary.json"))
    v, e = uproot.open(FLUX)["h_flux_ear2"].to_numpy()
    lo, hi = e[:-1], e[1:]
    n_bin = v * np.log(hi / lo)                 # neutrons per bin per pulse
    Emid = np.sqrt(lo * hi) / 1e6               # MeV
    out = {"flux_file": str(FLUX), "units": "h_flux_ear2: E dN/dE per pulse (whole beam), x ln(hi/lo) -> n/bin/pulse",
           "assumed_protons_per_pulse": PPP_FILE, "dedicated_pulse_protons": PPP_DEDICATED}
    integ = {}
    for thr in (0.1, 1, 20, 100):
        sel = lo >= thr * 1e6
        part = (lo < thr * 1e6) & (hi > thr * 1e6)
        integ[f">{thr:g}MeV"] = float(n_bin[sel].sum() + (n_bin[part] * np.log(hi[part] / (thr * 1e6))
                                                         / np.log(hi[part] / lo[part])).sum())
    integ["all"] = float(n_bin.sum())
    out["flux_integrals_per_7e12_pulse"] = integ
    print("Phase-4 EAR2 neutrons per pulse (7e12 p):", {k: f"{x:.3g}" for k, x in integ.items()})

    for tgt in ("capsule", "none"):
        pts = sorted((o["run"]["E_MeV"], o["q_e_mean4"], o["q_e_mean4_err"],
                      o["q_e"], o["q_e_err"]) for o in S.values()
                     if o["run"]["geom"] == "beam" and o["run"]["particle"] == "neutron"
                     and o["run"]["target"] == tgt)
        if not pts:
            continue
        T = np.array([p[0] for p in pts]); R = np.array([p[1] for p in pts])
        Rerr = np.array([p[2] for p in pts]); Ra = np.array([p[3] for p in pts])
        # log-log interpolation, floor zero responses at a tiny value
        Rl = np.log(np.maximum(R, 1e-12))
        sel = (Emid >= T.min()) & (Emid <= T.max())
        Rint = np.exp(np.interp(np.log(Emid[sel]), np.log(T), Rl))
        Rint[Rint < 1e-10] = 0
        contrib = n_bin[sel] * Rint
        tot = contrib.sum()
        # error: propagate each grid point's relative error to the flux share nearest to it
        idx = np.abs(np.log(Emid[sel])[:, None] - np.log(T)[None, :]).argmin(1)
        share = np.array([contrib[idx == k].sum() for k in range(len(T))])
        relerr = np.where(R > 0, Rerr / np.where(R > 0, R, 1), 1.0)
        err = np.sqrt(((share * relerr) ** 2).sum())
        per_arm = []
        for a in range(4):
            ra = np.exp(np.interp(np.log(Emid[sel]), np.log(T), np.log(np.maximum(Ra[:, a], 1e-12))))
            ra[ra < 1e-10] = 0
            per_arm.append(float((n_bin[sel] * ra).sum()))
        # share of the fold by decade
        dec = {}
        for a_, b_ in ((0.1, 1), (1, 10), (10, 100), (100, 1000)):
            m = (Emid[sel] >= a_) & (Emid[sel] < b_)
            dec[f"{a_:g}-{b_:g}MeV"] = float(contrib[m].sum() / tot) if tot > 0 else 0
        scale = PPP_DEDICATED / PPP_FILE
        out[tgt] = {"T_grid_MeV": T.tolist(), "R_e_per_chamber_per_n": R.tolist(), "R_err": Rerr.tolist(),
                    "electrons_per_chamber_per_7e12_pulse": float(tot), "err": float(err),
                    "electrons_per_chamber_per_8.5e12_pulse": float(tot * scale),
                    "per_arm_DBAC_per_8.5e12_pulse": [x * scale for x in per_arm],
                    "share_by_decade": dec}
        print(f"{tgt:8s}: {tot*scale:.3g} ± {err*scale:.2g} primary electrons per chamber per 8.5e12 pulse "
              f"(D,B,A,C = {', '.join(f'{x*scale:.3g}' for x in per_arm)}); by decade {dec}")
    out["measured_range_electrons_per_chamber"] = [2e8, 2e9]
    json.dump(out, open(HERE / "results/neutron_fold.json", "w"), indent=1)


if __name__ == "__main__":
    main()
