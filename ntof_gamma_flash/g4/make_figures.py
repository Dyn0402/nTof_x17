#!/usr/bin/env python3
"""Figures for the gamma-flash Geant4 response (reads results/ from reduce.py).

Writes to $WORK_DATA/nTof_x17/gamma_flash/out/g4/.  Document figures (~3:2, 10.5 pt).
"""
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
OUT = Path(os.environ.get("WORK_DATA", "/media/ucla/work")) / "nTof_x17/gamma_flash/out/g4"
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e4e4e4", "grid.linewidth": 0.6,
                     "axes.axisbelow": True, "legend.frameon": False, "figure.dpi": 130})

S = json.load(open(RES / "response_summary.json"))
PN = {"gamma": "photons", "neutron": "neutrons", "mu-": "mu-", "e-": "e-", "e+": "e+",
      "proton": "protons", "pi-": "pi-"}


def series(geom, target, particle, key="q_e_mean4"):
    pts = []
    for c, o in S.items():
        r = o["run"]
        if r["geom"] == geom and r["target"] == target and r["particle"] == particle:
            pts.append((r["E_MeV"], o[key], o[key + "_err"]))
    return np.array(sorted(pts)) if pts else np.zeros((0, 3))


def errplot(ax, arr, color, label, marker="o"):
    if not len(arr):
        return
    y = arr[:, 1]
    ok = y > 0
    ax.errorbar(arr[ok, 0], y[ok], yerr=np.minimum(arr[ok, 2], 0.95 * y[ok]), color=color, marker=marker,
                ms=5, lw=1.6, capsize=2, label=label)
    if (~ok).any():   # nothing seen: mark at the bottom
        ax.plot(arr[~ok, 0], np.full((~ok).sum(), ax.get_ylim()[0] if ax.get_ylim()[0] > 0 else 1e-6),
                "v", color=color, ms=5)


def fig_beam():
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 4.0), sharey=True)
    for ax, p in zip(axs, ("gamma", "neutron")):
        errplot(ax, series("beam", "capsule", p), C[0], "capsule in")
        errplot(ax, series("beam", "none", p), C[1], "no target", marker="s")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel("kinetic energy T [MeV]")
        ax.set_title(f"in-beam {PN[p]}", fontsize=10.5)
    axs[0].set_ylabel("primary electrons per chamber\nper beam particle (drift gas)")
    axs[0].legend()
    fig.tight_layout()
    fig.savefig(OUT / "response_beam.png")
    plt.close(fig)


def fig_field():
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 4.0), sharey=True)
    for ax, geom in zip(axs, ("halo", "iso")):
        for i, p in enumerate(("gamma", "neutron", "mu-", "e-", "proton", "pi-")):
            arr = series(geom, "capsule", p, "q_e_mean4_per_fluence")
            if len(arr):
                errplot(ax, arr, C[i], PN[p], marker="osD^vP"[i])
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel("kinetic energy T [MeV]")
        ax.set_title({"halo": "halo parallel to the beam (|x|,|z| < 60 cm)",
                      "iso": "isotropic field (1 m sphere)"}[geom], fontsize=10.5)
        ax.legend(fontsize=9)
    axs[0].set_ylabel("primary electrons per chamber\nper (particle / cm²)")
    fig.tight_layout()
    fig.savefig(OUT / "response_field.png")
    plt.close(fig)


REP = [("beam_capsule_g_1MeV", "beam γ 1 MeV"), ("beam_capsule_n_10MeV", "beam n 10 MeV"),
       ("halo_capsule_mum_1000MeV", "halo μ 1 GeV"), ("halo_capsule_n_100MeV", "halo n 100 MeV"),
       ("iso_capsule_g_1MeV", "iso γ 1 MeV"), ("iso_capsule_n_1MeV", "iso n 1 MeV")]


def load_prof(c):
    f = RES / "profiles" / f"{c}.npz"
    return np.load(f) if f.exists() else None


def fig_profiles():
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.8))
    for i, (c, lab) in enumerate(REP):
        p = load_prof(c)
        if p is None:
            continue
        for ax, h in zip(axs, ("hU", "hV", "hW")):
            v = sum(p[f"{h}_{a}"] for a in range(4))
            e = p[f"{h}_edges"]
            if v.sum() <= 0:
                continue
            ax.stairs(v / v.sum(), e, color=C[i], lw=1.6, label=lab)
    for ax, xl in zip(axs, ("u (across the chamber) [mm]", "v (along the beam, up) [mm]",
                            "w (depth from the window face) [mm]")):
        ax.set_xlabel(xl)
    axs[0].set_ylabel("fraction of drift-gas charge per bin")
    axs[2].legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(OUT / "profiles_uvw.png")
    plt.close(fig)


def fig_time():
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.0))
    for i, (c, lab) in enumerate(REP):
        p = load_prof(c)
        if p is None:
            continue
        v = sum(p[f"hTlin_{a}"] for a in range(4))
        vl = sum(p[f"hTlog_{a}"] for a in range(4))
        if vl.sum() <= 0:
            continue
        axs[0].stairs(v / vl.sum(), p["hTlin_edges"], color=C[i], lw=1.6, label=lab)
        # log panel: only t_rel > 0 (the first log bin holds t_rel <= 0.01 ns, incl. negative)
        e = p["hTlog_edges"]
        axs[1].stairs(np.cumsum(vl) / vl.sum(), e, color=C[i], lw=1.6, label=lab)
    axs[0].set_xlabel("t_rel [ns]  (0 = unscattered photon at the capsule height)")
    axs[0].set_ylabel("fraction of drift-gas charge per 0.25 ns")
    axs[0].set_xlim(-3, 45)
    axs[1].set_xlabel("log10(t_rel / ns)   (first bin: t_rel ≤ 0.01 ns, negative included)")
    axs[1].set_ylabel("cumulative fraction of drift-gas charge")
    axs[1].set_xlim(-2, 8.2)
    axs[0].legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "time_structure.png")
    plt.close(fig)


def fig_ratio():
    rows = []
    for c, o in S.items():
        g = np.mean(o["drift_eV"])
        if g <= 0 or o["rel_mean4"] > 0.5:
            continue
        rows.append((c, [np.mean(o[f"{k}_eV"]) / g for k in ("sipm", "back", "liq")]))
    rows.sort(key=lambda r: r[1][0])
    fig, ax = plt.subplots(figsize=(8, 0.2 * len(rows) + 1.2))
    y = np.arange(len(rows))
    for j, (k, lab) in enumerate(((0, "SiPM wall (3 mm PVT)"), (1, "plastics (2 × 2 cm PVT)"), (2, "liquid (2 cm)"))):
        ax.plot([r[1][k] for r in rows], y, "osD"[j], color=C[j], ms=4.5, label=lab, ls="none")
    ax.set_yticks(y, [r[0] for r in rows], fontsize=7)
    ax.set_xscale("log")
    ax.set_xlabel("scintillator energy / drift-gas energy (same chamber arm, mean over arms)")
    ax.legend(fontsize=8.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "scint_over_gas.png")
    plt.close(fig)


def fig_breakdown():
    sel = [c for c in ("beam_capsule_g_0.1MeV", "beam_capsule_g_1MeV", "beam_capsule_g_10MeV",
                       "beam_capsule_g_1000MeV", "beam_capsule_n_1MeV", "beam_capsule_n_10MeV",
                       "beam_capsule_n_100MeV", "beam_capsule_n_1000MeV", "beam_none_n_100MeV",
                       "halo_capsule_mum_1000MeV", "halo_capsule_g_1MeV", "halo_capsule_n_10MeV",
                       "halo_capsule_n_1000MeV", "iso_capsule_g_1MeV", "iso_capsule_n_1MeV") if c in S]
    for kind, fname in (("species", "breakdown_species.png"), ("origin", "breakdown_origin.png")):
        cats = []
        for c in sel:
            for k in S[c][f"by_{kind}"]:
                if k not in cats:
                    cats.append(k)
        tot = {k: sum(S[c][f"by_{kind}"].get(k, 0) for c in sel) for k in cats}
        cats = sorted(cats, key=lambda k: -tot[k])
        if len(cats) > 8:
            cats = cats[:7] + ["(rest)"]
        fig, ax = plt.subplots(figsize=(9, 0.32 * len(sel) + 1.6))
        left = np.zeros(len(sel))
        for i, k in enumerate(cats):
            if k == "(rest)":
                v = np.array([1 - sum(S[c][f"by_{kind}"].get(kk, 0) for kk in cats[:-1]) for c in sel])
                col = "#b0b0b0"
            else:
                v = np.array([S[c][f"by_{kind}"].get(k, 0) for c in sel])
                col = C[i]
            ax.barh(np.arange(len(sel)), v, left=left, color=col, edgecolor="white", lw=1, label=k)
            left += v
        ax.set_yticks(np.arange(len(sel)), sel, fontsize=8)
        ax.invert_yaxis()
        ax.set_xlim(0, 1)
        ax.set_xlabel(f"fraction of drift-gas charge, by {'depositing species' if kind == 'species' else 'birth volume of the depositing track'}")
        ax.legend(fontsize=8, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.18 - 0.02 * 15 / len(sel)))
        ax.grid(False)
        fig.tight_layout()
        fig.savefig(OUT / fname, bbox_inches="tight")
        plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    fig_beam(); fig_field(); fig_profiles(); fig_time(); fig_ratio(); fig_breakdown()
    print("figures in", OUT)
