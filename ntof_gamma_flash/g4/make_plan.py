#!/usr/bin/env python3
"""Case list of the gamma-flash response campaign and the job plans.

stage1: every case, 2 jobs of ~150 CPU-s (rate guesses from the timing runs).
stage2: from the stage-1 precision (reduce.py summary), the number of extra
        jobs that brings the per-arm relative error of the drift-gas mean to
        ~10 %, capped per case by a CPU budget.
Usage: make_plan.py stage1 | make_plan.py stage2 <summary.json> [--budget-core-h H]
"""
import json
import math
import sys
from pathlib import Path

from run_campaign import case_name

HERE = Path(__file__).resolve().parent


def cases():
    out = []
    for tgt in ("capsule", "none"):
        out += [case_name("beam", tgt, "gamma", e) for e in (0.1, 0.3, 1, 3, 10, 30, 100, 1000)]
        out += [case_name("beam", tgt, "neutron", e) for e in (0.1, 1, 3, 10, 30, 100, 300, 1000)]
        out += [case_name("beam", tgt, p, e) for p, e in
                (("e-", 10), ("e-", 100), ("e+", 10), ("e+", 100), ("mu-", 1000), ("mu-", 10000))]
    out += [case_name("halo", "capsule", "mu-", e) for e in (300, 1000, 3000, 10000)]
    out += [case_name("halo", "capsule", "gamma", e) for e in (0.3, 1, 3, 10, 100)]
    out += [case_name("halo", "capsule", "neutron", e) for e in (1, 10, 100, 1000)]
    out += [case_name("halo", "capsule", p, e) for p, e in
            (("e-", 10), ("e-", 100), ("proton", 1000), ("pi-", 1000))]
    out += [case_name("iso", "capsule", "gamma", e) for e in (0.3, 1, 3, 10)]
    out += [case_name("iso", "capsule", "neutron", e) for e in (0.1, 1, 10, 100)]
    return out


def rate_guess(name):
    """events per CPU-second, rough, from the timing runs"""
    geom, tgt, p, e = name.split("_")
    e = float(e[:-3])
    if geom == "beam":
        if p == "g":
            return 10000 if e <= 10 else 2000
        if p == "n":
            return (5000 if tgt == "none" else 2500) if e <= 30 else (2000 if tgt == "none" else 900)
        if p == "mum":
            return 3000
        return 1000 if e <= 10 else 300
    if geom == "halo":
        if p == "g":
            return 4000 if e <= 10 else 800
        if p == "mum":
            return 600
        if p == "n":
            return 2000 if e <= 10 else 500
        return 300 if p in ("em",) and e <= 10 else 250
    if p == "g":
        return 4500
    return 1500 if e <= 10 else 500


def main():
    if sys.argv[1] == "stage1":
        plan = {}
        for c in cases():
            nev = int(round(rate_guess(c) * 150, -2))
            plan[c] = {"jobs": 2, "nev": nev, "sec_per_job": 150}
        json.dump(plan, open(HERE / "plans/stage1.json", "w"), indent=1)
        print(len(plan), "cases,", 2 * len(plan), "jobs, ~", 2 * len(plan) * 150 / 3600, "core-h")
    elif sys.argv[1] == "stage2":
        summ = json.load(open(sys.argv[2]))
        budget_h = float(sys.argv[sys.argv.index("--budget-core-h") + 1]) if "--budget-core-h" in sys.argv else 40
        st1 = json.load(open(HERE / "plans/stage1.json"))
        want = {}
        for c, s in summ.items():
            if c not in st1:
                continue
            nev, jobs = st1[c]["nev"], st1[c]["jobs"]
            sec_per_ev = s["cpu_s"] / s["nEvents"]
            rel = s["rel_arm_max"]               # worst arm, per-arm mean drift q
            if not math.isfinite(rel) or rel <= 0:
                rel = 3.0                        # nothing seen yet: assume ~1/9 of the stat needed
            n_need = s["nEvents"] * (rel / 0.10) ** 2
            extra_ev = max(0.0, n_need - s["nEvents"])
            want[c] = (extra_ev, extra_ev * sec_per_ev, sec_per_ev)
        # cap each case at budget/ncase*3 and the total at budget
        tot = sum(v[1] for v in want.values())
        cap_case = budget_h * 3600 / len(want) * 4
        plan = dict(st1)
        spent = 0
        for c, (extra_ev, cpu, spe) in sorted(want.items(), key=lambda kv: kv[1][1]):
            cpu = min(cpu, cap_case)
            nev = st1[c]["nev"]
            # job length: aim at ~600 s per job for the long cases
            nev_job = max(nev, int(round(600 / spe, -2)))
            extra_jobs = math.ceil(cpu / (nev_job * spe)) if cpu > 0 else 0
            plan[c] = {"jobs": st1[c]["jobs"], "nev": nev, "sec_per_job": nev * spe}
            if extra_jobs:
                plan[c + "#b"] = {"jobs": extra_jobs, "nev": nev_job, "sec_per_job": nev_job * spe,
                                  "case": c}
            spent += extra_jobs * nev_job * spe
        json.dump(plan, open(HERE / "plans/stage2.json", "w"), indent=1)
        print(f"wanted {tot/3600:.1f} core-h, planned {spent/3600:.1f} core-h (cap/case {cap_case/3600:.2f} h)")


if __name__ == "__main__":
    main()
