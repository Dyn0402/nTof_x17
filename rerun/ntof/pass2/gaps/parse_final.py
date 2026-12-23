#!/usr/bin/env python3
"""parse_final.py FILE... -- results/final_gaps.csv from the output of team/foil/final.py (quadratic tan-offset field, beam-off noise, area matched)."""
import re, sys
from pathlib import Path
import pandas as pd
o = []
for f in sys.argv[1:]:
    l = next(x for x in open(f) if re.match(r'\w deg 2 cells', x)); n = r'([-+]?[\d.]+)\+-([\d.]+)'
    for part, a, b, c in (('all', ' all ', ' nTOF ', ' bench '), ('x<0', ' x<0 ', ' nTOF x<0 ', ' bench x<0 '), ('x>0', ' x>0 ', ' nTOF x>0 ', ' bench x>0 ')):
        d, t, b_ = (re.search(re.escape(k) + n, l).groups() for k in (a, b, c)); o.append(dict(arm=l[0], part=part, ntof=t[0], ntof_err=t[1], bench=b_[0], bench_err=b_[1], diff=d[0], diff_err=d[1]))
R = pd.DataFrame(o); print(R.to_string(index=False)); R.to_csv(Path(__file__).resolve().parent / 'results/final_gaps.csv', index=False)
