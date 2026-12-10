#!/usr/bin/env python3
"""Order the not-yet-started D pass-2 jobs longest-first by their pass-1 wall time.
Run on lxplus in ~/x17rerun/ntof/pass2_2026-12-01.  Writes jobs_D_rest_sorted.txt and prints a check."""
import re, sys, time, datetime, os
P1 = os.path.expanduser("~/x17rerun/ntof/pass1")
EV = re.compile(r"^(\d{3}) \((\d+)\.(\d+)\.\d+\) (\d\d/\d\d) (\d\d:\d\d:\d\d)")

def walls(logf, cluster):
    """proc -> wall hours of the last attempt that terminated (001 -> 005)."""
    start, out = {}, {}
    for line in open(logf, errors="replace"):
        m = EV.match(line)
        if not m or int(m.group(2)) != cluster:
            continue
        code, proc = m.group(1), int(m.group(3))
        t = time.mktime(time.strptime("2026/%s %s" % (m.group(4), m.group(5)), "%Y/%m/%d %H:%M:%S"))
        if code == "001":
            start[proc] = t
        elif code == "005" and proc in start:
            out[proc] = (t - start[proc]) / 3600.0
    return out

def key(line):
    f = line.split()
    return tuple(f[:4])          # run, sub-run dir, acquisition, chamber

p1 = {}
for lst, logf, cl in [("pass_main.txt", "log/ntof.log", 4636418),
                      ("pass_d104_L1.txt", "log/ntof.log", 4636419),
                      ("pass_dbeam_L1.txt", "log_s13_dbeamL1/ntof.log", 4677439)]:
    w = walls(os.path.join(P1, logf), cl)
    for i, line in enumerate(open(os.path.join(P1, lst))):
        if line.strip() and i in w:
            p1[key(line)] = w[i]

jobs = [l for l in open("jobs_tomorrow_0.txt") if l.strip()]
w2 = walls("log_tomorrow_0/pass2.log", 4824386)
# every proc that has started (or is materialized) is not ours to resubmit
started = set(int(x) for x in sys.argv[1:]) if len(sys.argv) > 1 else set()
started |= set(w2)
for line in open("log_tomorrow_0/pass2.log", errors="replace"):
    m = EV.match(line)
    if m and m.group(1) == "001":
        started.add(int(m.group(3)))
# predictor quality on the finished D jobs
pairs = [(p1.get(key(jobs[p])), h) for p, h in w2.items() if p1.get(key(jobs[p])) is not None]
if pairs:
    import statistics as st
    xs, ys = zip(*pairs)
    mx, my = st.mean(xs), st.mean(ys); r = sum((a-mx)*(b-my) for a, b in pairs) / (len(pairs) * st.pstdev(xs) * st.pstdev(ys))
    ratio = st.median([y / x for x, y in pairs if x > 0])
    print("check: %d finished D jobs with a pass-1 time; corr(pass1, pass2) = %.2f; median pass2/pass1 = %.2f" % (len(pairs), r, ratio))
rest = [(p, jobs[p]) for p in range(len(jobs)) if p not in started]
miss = [p for p, l in rest if key(l) not in p1]
med = sorted(p1[key(l)] for p, l in rest if key(l) in p1)
fill = med[len(med) // 2] if med else 0
rest.sort(key=lambda pl: -p1.get(key(pl[1]), fill))
with open("jobs_D_rest_sorted.txt", "w") as f:
    for p, l in rest:
        f.write(l if l.endswith("\n") else l + "\n")
with open("jobs_D_rest_sorted.procs", "w") as f:
    f.write("\n".join(str(p) for p, l in rest) + "\n")
hs = [p1.get(key(l), fill) for p, l in rest]
print("jobs: %d total, %d started/materialized, %d to resubmit (%d without a pass-1 time -> median %.1f h)"
      % (len(jobs), len(started), len(rest), len(miss), fill))
print("pass-1 hours of the rest: sum %.0f, top %.1f, median %.1f, >8 h %d" % (sum(hs), hs[0], hs[len(hs)//2], sum(h > 8 for h in hs)))
