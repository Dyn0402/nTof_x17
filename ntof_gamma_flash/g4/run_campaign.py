#!/usr/bin/env python3
"""Run the Geant4 gamma-flash response campaign (MX17_Full_Geant, branch gamma-flash).

Each case is one (geometry, target, particle, kinetic energy).  A case is split
into jobs of `nev` events with distinct seeds; jobs run in a process pool
(at most --procs, default 11, single-threaded Geant4 each).  Outputs:
  $WORK_DATA/nTof_x17/gamma_flash/g4/<case>/<case>_s<seed>_t0.root  (+ .log)
A job whose ROOT file exists with a FlashRun tree is skipped (resumable).

Usage:
  run_campaign.py timing                 # ~short runs of representative cases
  run_campaign.py run --plan plan.json   # the campaign (plan = {case: n_jobs, nev})
"""
import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

G4 = Path.home() / "Software/geant4-11.4.3"
ROOT = Path.home() / "Software/root_6_40"
REPO = Path.home() / "CLionProjects/MX17_Full_Geant_gflash"
BIN = REPO / "build-gflash/mx17_full_sim"
PROFILE = REPO / "data/ear2_profile_july2021_L19.3.root"
WORK = Path(os.environ.get("WORK_DATA", "/media/ucla/work")) / "nTof_x17/gamma_flash/g4"
GAS = "ArIso9010"

ENV = dict(os.environ)
ENV["LD_LIBRARY_PATH"] = f"{G4}/lib:{ROOT}/lib:" + ENV.get("LD_LIBRARY_PATH", "")


def case_name(geom, target, particle, e_mev):
    p = {"gamma": "g", "neutron": "n", "e-": "em", "e+": "ep", "mu-": "mum",
         "proton": "p", "pi-": "pim"}[particle]
    return f"{geom}_{target}_{p}_{e_mev:g}MeV"


def parse_case(name):
    geom, target, p, e = name.split("_")
    particle = {"g": "gamma", "n": "neutron", "em": "e-", "ep": "e+", "mum": "mu-",
                "p": "proton", "pim": "pi-"}[p]
    return geom, target, particle, float(e[:-3])


def command(name, nev, seed, out):
    geom, target, particle, e = parse_case(name)
    cmd = [str(BIN), "-n", str(nev), "-t", "1", "-s", str(seed), "-g", GAS, "-o", str(out),
           "--flash-source", particle, f"{e:g}", geom]
    if geom == "beam":
        cmd += ["--flash-profile", str(PROFILE)]
    if target == "none":
        cmd += ["--target", "none"]
    return cmd


def done(out):
    f = Path(str(out) + "_t0.root")
    if not f.exists() or f.stat().st_size < 1000:
        return False
    try:
        import uproot
        with uproot.open(f) as r:
            return "FlashRun" in r and r["FlashRun"].num_entries == 1
    except Exception:
        return False


def run_job(name, nev, seed):
    d = WORK / name
    d.mkdir(parents=True, exist_ok=True)
    out = d / f"{name}_s{seed}"
    if done(out):
        return name, seed, 0.0, "skip"
    t0 = time.time()
    with open(str(out) + ".log", "w") as log:
        rc = subprocess.run(command(name, nev, seed, out), stdout=log, stderr=subprocess.STDOUT,
                            env=ENV, cwd=d).returncode
    dt = time.time() - t0
    return name, seed, dt, ("ok" if rc == 0 and done(out) else f"FAIL rc={rc}")


def seed_of(name, j):
    # deterministic, distinct per case and job
    import zlib
    return (zlib.crc32(name.encode()) % 100000) * 1000 + j + 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["timing", "run"])
    ap.add_argument("--plan")
    ap.add_argument("--procs", type=int, default=11)
    ap.add_argument("--only", nargs="*", help="case-name substrings to restrict to")
    a = ap.parse_args()

    if a.mode == "timing":
        jobs = [(n, nev, 900000 + i) for i, (n, nev) in enumerate([
            ("beam_capsule_g_1MeV", 200000), ("beam_capsule_g_1000MeV", 20000),
            ("beam_capsule_n_1MeV", 50000), ("beam_capsule_n_1000MeV", 10000),
            ("beam_none_n_10MeV", 50000), ("halo_capsule_mum_1000MeV", 20000),
            ("halo_capsule_n_1000MeV", 5000), ("halo_capsule_p_1000MeV", 5000),
            ("iso_capsule_n_1MeV", 20000), ("iso_capsule_g_1MeV", 50000),
            ("halo_capsule_g_1MeV", 50000)])]
        jobs = [(f"timing/{n}", nev, s) for n, nev, s in jobs]
    else:
        plan = json.load(open(a.plan))
        jobs = []
        for name, p in plan.items():
            if a.only and not any(s in name for s in a.only):
                continue
            case = p.get("case", name)          # "<case>#b" entries: top-up jobs
            j0 = 100 * name.count("#")          # distinct seeds for each top-up stage
            for j in range(p["jobs"]):
                jobs.append((case, p["nev"], seed_of(case, j0 + j), p.get("sec_per_job", 0)))
        # longest jobs first (load balance)
        jobs.sort(key=lambda t: -t[3])
        jobs = [t[:3] for t in jobs]

    print(f"{len(jobs)} jobs on {a.procs} processes", flush=True)
    t0 = time.time()
    with ThreadPoolExecutor(a.procs) as ex:
        futs = [ex.submit(run_job_wrapped, *j) for j in jobs]
        for k, f in enumerate(as_completed(futs), 1):
            name, seed, dt, st = f.result()
            print(f"[{k}/{len(jobs)} {time.time()-t0:7.0f}s] {name} s{seed} {dt:7.1f}s {st}", flush=True)


def run_job_wrapped(name, nev, seed):
    if name.startswith("timing/"):
        real = name.split("/", 1)[1]
        d = WORK / "timing"
        d.mkdir(parents=True, exist_ok=True)
        out = d / f"{real}_s{seed}"
        t0 = time.time()
        with open(str(out) + ".log", "w") as log:
            rc = subprocess.run(command(real, nev, seed, out), stdout=log,
                                stderr=subprocess.STDOUT, env=ENV, cwd=d).returncode
        return real, seed, time.time() - t0, f"rc={rc} nev={nev} ev/s={nev/(time.time()-t0):.1f}"
    return run_job(name, nev, seed)


if __name__ == "__main__":
    main()
