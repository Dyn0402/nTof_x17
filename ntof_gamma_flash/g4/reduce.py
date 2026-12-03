#!/usr/bin/env python3
"""Reduce the gamma-flash Geant4 campaign to response tables.

Reads every  $WORK_DATA/nTof_x17/gamma_flash/g4/<case>/<case>_s*_t0.root  (FlashRun,
FlashEvt, FlashGroup, histograms written by FlashScorer, MX17_Full_Geant branch
gamma-flash) and writes, in results/:
  response_summary.json   everything per case (per arm and 4-arm mean)
  response_gas.csv        drift-gas primary electrons per source particle (and per
                          unit fluence for halo/iso), per chamber, with errors
  response_scint.csv      SiPM wall / plastics / liquid energy per source, and /gas
  response_breakdown.csv  drift-gas share by depositing species, by birth volume,
                          by creator process (4 arms summed)
  response_bands.csv      strip-band <q> and <q^2>/<q> (centre and edge, v and u bands)
  response_time.csv       drift-gas fraction in t_rel windows
  profiles/<case>.npz     u, v, w, t histograms (4 arms) and the full band arrays
Per source particle = per particle thrown.  Chambers: sim arm 0 = D (+x),
1 = B (-x), 2 = A (+z), 3 = C (-z).  q = E_dep / W, W = 26 eV.
"""
import csv
import glob
import json
import os
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import uproot

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
WORK = Path(os.environ.get("WORK_DATA", "/media/ucla/work")) / "nTof_x17/gamma_flash/g4"
ARM = ["D", "B", "A", "C"]
W_EV = 26.0
TWIN = ["<10ns", "10-100ns", "0.1-1us", "1-10us", "10us-1ms", "1-100ms"]

SPECIES = [("e-", "e-"), ("e+", "e+"), ("proton", "proton"), ("light ion (d,t,3He,alpha)", None),
           ("heavier nucleus (recoil/fragment)", None), ("muon", None), ("pion", None),
           ("gamma/neutron local deposit", None), ("other", None)]


def species_cat(p):
    if p in ("e-", "e+", "proton"):
        return p
    if p in ("deuteron", "triton", "He3", "alpha"):
        return "light ion (d,t,3He,alpha)"
    if p in ("mu-", "mu+"):
        return "muon"
    if p in ("pi-", "pi+"):
        return "pion"
    if p in ("gamma", "neutron"):
        return "gamma/neutron local deposit"
    if re.match(r"^[A-Z][a-z]?\d+", p):
        return "heavier nucleus (recoil/fragment)"
    return "other"


def origin_cat(v, proc=""):
    if proc == "primary":
        return "source particle itself"
    if v in ("DriftGas", "AmpGas"):
        return "gas (drift/amp)"
    if v in ("WindowGapGas", "WindowBulgeGas"):
        return "window-gap gas"
    if v in ("GasWindow_Mylar", "GasWindow_Al", "WindowFlange_Al"):
        return "window (mylar) + flange"
    if v.startswith("DriftCathode"):
        return "cathode (kapton/Cu)"
    if v in ("Micromesh", "BulkPillar", "ResistivePaste", "ResistLayer") or v.startswith(("MX17Mesh", "MX17Resist")):
        return "mesh/pillars/resistive"
    if v.startswith(("PCB_Cu", "PCB_FR4", "PCB_Kapton", "MX17PCB", "FieldCagePCB", "GasFrame")):
        return "readout PCB / frame / field cage"
    if v in ("PCB_Rohacell", "PCB_BackMylar", "PCB_AlFoil", "SupportPlate_Al"):
        return "backing + Al support plate"
    if v.startswith("He3"):
        return "capsule (3He/Al/CFRP)"
    if v == "World":
        return "air"
    if v.startswith(("PlasticScint", "BackScint", "LiqScint", "LS_")):
        return "scintillators / LS vessel"
    return "other"


def proc_cat(p):
    return {"compt": "Compton", "phot": "photoelectric", "conv": "pair conversion",
            "eIoni": "delta ray (eIoni)", "muIoni": "delta ray (muIoni)", "hIoni": "delta ray (hIoni)",
            "ionIoni": "delta ray (ionIoni)", "primary": "primary",
            "hadElastic": "hadronic elastic", "neutronInelastic": "n inelastic",
            "protonInelastic": "hadron inelastic", "pi-Inelastic": "hadron inelastic",
            "pi+Inelastic": "hadron inelastic", "nCapture": "n capture",
            "annihil": "annihilation", "eBrem": "bremsstrahlung", "photonNuclear": "photonuclear",
            "Decay": "decay", "RadioactiveDecay": "radioactive decay"}.get(p, p)


def reduce_case(d):
    files = sorted(glob.glob(str(d / "*_t0.root")))
    N = 0
    run = None
    s1 = defaultdict(lambda: np.zeros(4))      # Σx per arm (eV)
    s2 = defaultdict(lambda: np.zeros(4))      # Σx²
    s12 = np.zeros(4)                           # Σ gas·liq etc not needed; keep total-chamber pair
    tot1 = tot2 = 0.0                           # 4-arm sum per event
    tw = np.zeros((4, 6))
    nhit = np.zeros(4)
    grp = defaultdict(float)
    grp_prompt = defaultdict(float)
    hists = {}
    nfiles = 0
    for fn in files:
        try:
            f = uproot.open(fn)
            r = f["FlashRun"].arrays(library="np")
        except Exception:
            continue
        nfiles += 1
        N += int(r["nEvents"][0])
        if run is None:
            run = {k: (r[k][0].item() if hasattr(r[k][0], "item") else r[k][0]) for k in r}
        e = f["FlashEvt"].arrays(library="np")
        for k in ("drift", "amp", "sipm", "back", "liq"):
            x = e[k]
            s1[k] += x.sum(0)
            s2[k] += (x * x).sum(0)
        t = e["drift"].sum(1)
        tot1 += t.sum()
        tot2 += (t * t).sum()
        tw += e["driftT"].sum(0)
        nhit += (e["drift"] > 0).sum(0)
        g = f["FlashGroup"].arrays(["arm", "det", "particle", "origin_vol", "origin_proc",
                                    "edep", "edep_prompt"], library="pd")
        if len(g):
            for key, v in g.groupby(["det", "arm", "particle", "origin_vol", "origin_proc"])[["edep", "edep_prompt"]].sum().iterrows():
                grp[key] += v["edep"]
                grp_prompt[key] += v["edep_prompt"]
        for a in range(4):
            for h in ("hU", "hV", "hW", "hTlin", "hTlog", "hBandVq", "hBandVq2", "hBandVn",
                      "hBandUq", "hBandUq2", "hBandUn"):
                v, edges = f[f"{h}_{a}"].to_numpy()
                key = (h, a)
                if key in hists:
                    hists[key][0] += v
                else:
                    hists[key] = [v.copy(), edges]
    if N == 0:
        return None

    out = {"case": d.name, "nEvents": N, "nfiles": nfiles, "run": run}
    for k in ("drift", "amp", "sipm", "back", "liq"):
        m = s1[k] / N
        var = s2[k] / N - m * m
        err = np.sqrt(np.maximum(var, 0) / N)
        out[f"{k}_eV"] = m.tolist()
        out[f"{k}_eV_err"] = err.tolist()
    m = np.array(out["drift_eV"]) / W_EV
    err = np.array(out["drift_eV_err"]) / W_EV
    out["q_e"] = m.tolist()
    out["n_events_gas_hit"] = nhit.tolist()
    out["q_e_err"] = err.tolist()
    # 4-arm: mean per chamber = (Σ arms)/4, error from the per-event 4-arm sum
    mt = tot1 / N
    vt = tot2 / N - mt * mt
    out["q_e_mean4"] = mt / 4 / W_EV
    out["q_e_mean4_err"] = np.sqrt(max(vt, 0) / N) / 4 / W_EV
    rel = np.where(m > 0, err / np.where(m > 0, m, 1), np.inf)
    out["rel_arm"] = rel.tolist()
    out["rel_arm_max"] = float(rel.max())
    out["rel_mean4"] = out["q_e_mean4_err"] / out["q_e_mean4"] if out["q_e_mean4"] > 0 else float("inf")
    # per-event chamber-total variance/mean (a whole-chamber current noise measure)
    q_ev2 = s2["drift"] / N / W_EV ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        out["chamber_q2_over_q"] = (q_ev2 / m).tolist()
    area = run.get("area_cm2", 0.0)
    out["area_cm2"] = area
    if run["geom"] in ("halo", "iso"):
        out["q_e_per_fluence"] = (m * area).tolist()            # electrons per (particle/cm²)
        out["q_e_per_fluence_err"] = (err * area).tolist()
        out["q_e_mean4_per_fluence"] = out["q_e_mean4"] * area
        out["q_e_mean4_per_fluence_err"] = out["q_e_mean4_err"] * area
    # time windows (drift gas, fraction per window, 4 arms summed and per arm)
    tws = tw.sum(0)
    out["time_frac"] = (tws / tws.sum()).tolist() if tws.sum() > 0 else [0] * 6
    # breakdowns: drift gas, 4 arms summed; fractions of the total
    for name, fn_ in (("species", lambda k: species_cat(k[2])), ("origin", lambda k: origin_cat(k[3], k[4])),
                      ("proc", lambda k: proc_cat(k[4])), ("origin_vol", lambda k: k[3])):
        acc = defaultdict(float)
        for k, v in grp.items():
            if k[0] == 0:
                acc[fn_(k)] += v
        tot = sum(acc.values())
        out[f"by_{name}"] = {k: v / tot for k, v in sorted(acc.items(), key=lambda kv: -kv[1])} if tot > 0 else {}
    # species x origin (top) for the summary text
    acc = defaultdict(float)
    for k, v in grp.items():
        if k[0] == 0:
            acc[f"{species_cat(k[2])} | {origin_cat(k[3], k[4])} | {proc_cat(k[4])}"] += v
    tot = sum(acc.values())
    out["by_species_origin_proc_top"] = {k: v / tot for k, v in sorted(acc.items(), key=lambda kv: -kv[1])[:12]} if tot > 0 else {}
    # scintillator breakdown by species (which particle deposits there)
    for det, nm in ((2, "sipm"), (3, "back"), (4, "liq")):
        acc = defaultdict(float)
        for k, v in grp.items():
            if k[0] == det:
                acc[species_cat(k[2])] += v
        tot = sum(acc.values())
        out[f"{nm}_by_species"] = {k: v / tot for k, v in sorted(acc.items(), key=lambda kv: -kv[1])} if tot > 0 else {}
    # strip bands
    bands = {}
    for ax in ("V", "U"):
        q = np.array([hists[(f"hBand{ax}q", a)][0] for a in range(4)])
        q2 = np.array([hists[(f"hBand{ax}q2", a)][0] for a in range(4)])
        nn = np.array([hists[(f"hBand{ax}n", a)][0] for a in range(4)])
        edges = hists[(f"hBand{ax}q", 0)][1]
        cen = 0.5 * (edges[1:] + edges[:-1])
        bands[ax] = (cen, q, q2, nn)
        # centre band: the two bands adjoining 0 averaged; edge band: centre at ~+-170 (v) / +-190 (u)
        pos_edge = 170.0 if ax == "V" else 190.0
        sel = {"centre": np.abs(cen) < 1.6, "edge": np.abs(np.abs(cen) - pos_edge) < 0.8}
        for where, s in sel.items():
            mq = q[:, s].sum(1) / s.sum() / N                     # <q> per band per source
            mq2 = q2[:, s].sum(1) / s.sum() / N
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = mq2 / mq
            out[f"band{ax}_{where}_q"] = mq.tolist()
            out[f"band{ax}_{where}_q2_over_q"] = ratio.tolist()
            out[f"band{ax}_{where}_pos_mm"] = cen[s].tolist()
            # 4-arm pooled ratio
            out[f"band{ax}_{where}_q2_over_q_all"] = float(q2[:, s].sum() / q[:, s].sum()) if q[:, s].sum() > 0 else float("nan")
            out[f"band{ax}_{where}_nevents_hit"] = float(nn[:, s].sum())
        # all bands pooled inside the active area
        act = np.abs(cen) < (180.0 if ax == "V" else 199.5)
        out[f"band{ax}_active_q2_over_q_all"] = float(q2[:, act].sum() / q[:, act].sum()) if q[:, act].sum() > 0 else float("nan")
        out[f"band{ax}_active_q_mean"] = float(q[:, act].sum() / act.sum() / 4 / N)
    prof = {f"{h}_{a}": hists[(h, a)][0] for (h, a) in hists}
    prof.update({f"{h}_edges": hists[(h, 0)][1] for (h, a) in hists if a == 0})
    prof["N"] = N
    (RES / "profiles").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(RES / "profiles" / f"{d.name}.npz", **prof)
    return out


def main():
    RES.mkdir(exist_ok=True)
    cases = sorted(p for p in WORK.iterdir() if p.is_dir() and p.name.count("_") == 3
                   and p.name.split("_")[0] in ("beam", "halo", "iso"))
    # CPU time per job, from the runner logs
    cpu = defaultdict(float)
    for lg in glob.glob(str(HERE / "logs" / "*.log")):
        for line in open(lg):
            m = re.search(r"\] (\S+) s(\d+)\s+([\d.]+)s ok", line)
            if m:
                cpu[(m.group(1), m.group(2))] = float(m.group(3))
    summ = {}
    for d in cases:
        o = reduce_case(d)
        if o is None:
            continue
        o["cpu_s"] = sum(v for (c, s), v in cpu.items() if c == d.name) or 1.0
        summ[d.name] = o
        print(f"{d.name:28s} N={o['nEvents']:>10d}  q/chamber={o['q_e_mean4']:.4g} ± {o['q_e_mean4_err']:.2g}"
              f"  worst-arm rel={o['rel_arm_max']:.2f}", flush=True)
    json.dump(summ, open(RES / "response_summary.json", "w"), indent=1, default=float)

    def w(name, header, rows):
        with open(RES / name, "w", newline="") as fh:
            cw = csv.writer(fh)
            cw.writerow(header)
            cw.writerows(rows)

    hdr = ["case", "geom", "target", "particle", "T_MeV", "nEvents", "area_cm2",
           "q_mean4", "q_mean4_err"] + [f"q_{c}" for c in ARM] + [f"q_{c}_err" for c in ARM] + \
          ["q_mean4_per_fluence", "q_mean4_per_fluence_err"] + [f"q_{c}_per_fluence" for c in ARM] + \
          ["chamber_q2_over_q_mean4"]
    rows = []
    for c, o in summ.items():
        r = o["run"]
        pf = o.get("q_e_per_fluence", [np.nan] * 4)
        with np.errstate(invalid="ignore"):
            cq = float(np.nanmean(o["chamber_q2_over_q"]))
        rows.append([c, r["geom"], r["target"], r["particle"], r["E_MeV"], o["nEvents"], o["area_cm2"],
                     o["q_e_mean4"], o["q_e_mean4_err"], *o["q_e"], *o["q_e_err"],
                     o.get("q_e_mean4_per_fluence", np.nan), o.get("q_e_mean4_per_fluence_err", np.nan),
                     *pf, cq])
    w("response_gas.csv", hdr, rows)

    hdr = ["case", "gas_eV_mean4"] + [f"{k}_eV_mean4" for k in ("sipm", "back", "liq")] + \
          [f"{k}_over_gas" for k in ("sipm", "back", "liq")] + \
          [f"{k}_eV_{c}" for k in ("sipm", "back", "liq") for c in ARM] + ["amp_eV_mean4"]
    rows = []
    for c, o in summ.items():
        g = np.mean(o["drift_eV"])
        vals = [np.mean(o[f"{k}_eV"]) for k in ("sipm", "back", "liq")]
        rows.append([c, g, *vals, *[v / g if g > 0 else np.nan for v in vals],
                     *[x for k in ("sipm", "back", "liq") for x in o[f"{k}_eV"]], np.mean(o["amp_eV"])])
    w("response_scint.csv", hdr, rows)

    rows = []
    for c, o in summ.items():
        for kind in ("species", "origin", "proc"):
            for k, v in o[f"by_{kind}"].items():
                rows.append([c, kind, k, v, v * o["q_e_mean4"]])
    w("response_breakdown.csv", ["case", "kind", "category", "fraction", "q_per_chamber"], rows)

    hdr = ["case"] + [f"band{ax}_{wh}_{s}" for ax in ("V", "U") for wh in ("centre", "edge")
                      for s in ("q_mean4", "q2_over_q_all", "nevents_hit")] + \
          ["bandV_active_q2_over_q_all", "bandU_active_q2_over_q_all"]
    rows = []
    for c, o in summ.items():
        row = [c]
        for ax in ("V", "U"):
            for wh in ("centre", "edge"):
                row += [float(np.mean(o[f"band{ax}_{wh}_q"])), o[f"band{ax}_{wh}_q2_over_q_all"],
                        o[f"band{ax}_{wh}_nevents_hit"]]
        row += [o["bandV_active_q2_over_q_all"], o["bandU_active_q2_over_q_all"]]
        rows.append(row)
    w("response_bands.csv", hdr, rows)
    w("response_time.csv", ["case"] + TWIN, [[c, *o["time_frac"]] for c, o in summ.items()])


if __name__ == "__main__":
    main()
