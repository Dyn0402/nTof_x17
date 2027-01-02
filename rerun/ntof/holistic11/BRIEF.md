# n_TOF follow-up, round 11 (from 2027-01-02): shared brief for all roles

Roles: `sim11` and `data11` (hard plastic pulses before 1 ms, simulation and data), `b12ctr11` (too many 12B-like decays in the counters),
`occ11` (Micromegas occupancy at early times, could X17 be measured there), `width11` (4.5 mm of extra pointing width).

**Read first:** `CLAUDE.md` of the repo; the top section of `HANDOFF.md`; `rerun/ntof/holistic10/README.md` (results and traps); `rerun/ntof/holistic9/README.md` (traps).

**Where:** small scripts, tables, figures and `FINDINGS.txt` in `rerun/ntof/holistic11/roles/<role>/` (under 5 MB, the repo is public). Everything else in `/media/ucla/work/ntof_pass2/holistic11/<role>/`.
Older rounds: `rerun/ntof/holisticN/roles/` and `/media/ucla/work/ntof_pass2/holisticN/<role>/`. Read from them, never change them.

**Method**
- Write the criteria (what result would mean what) in `CRITERIA.txt` before looking at the result. Say what was chosen after seeing data.
- First reproduce a known number with your own code. If you can't, stop and find out why.
- Mark each statement M (measured), S (simulated), I (inferred) or R (read). Give errors, and separate statistical from systematic ones.
- A failed control or an undecided answer is a result. Report it as it is, in the first lines.
- The data set is final. Never suggest new runs or hardware checks. No X17 limit from these data.
- Energy scale: `ntof_calorimetry/scint_cal.py`, always with `run=` or `period=`. Flux: `ear2_beam/flux.py`, never twice (the 0.96 is already inside `ana.npulse`).
- Geant4 11.4.1 (LCG_110) or the desktop 11.4.3, not 11.2.1.

**Limits**
- Other roles run on this desktop at the same time: at most 3 processes and 8 GB RAM each, at most 5 GB on ucla (it is 93 % full). Delete what can be made again.
- Do not commit, push, switch branches or edit files outside your own role folders. No changes to web pages, `HANDOFF.md`, papers or memory. No emails. The coordinator does all of that.
- lxplus only through the alias `lxplus`. Only `sim11` may submit condor jobs.
- Internal beam files (`holistic7/ppac2021`, question files, n_TOF slides) and numbers digitised from them stay on ucla, not in the repo folder.

**FINDINGS.txt:** at most about 80 lines. Answer first, then the table of numbers, method, controls, choices after seeing data, open points, what you are least sure of, scripts.
