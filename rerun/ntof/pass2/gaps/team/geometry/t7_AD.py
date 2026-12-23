"""A-D against B-D centroid lines (existing d_b/line_kw tables, 12 sub-runs of run_149, same fits of D): no B in the A-D ones."""
from bdlib import *
for lab in ('v1','d2','d2pin'):
    f=W/f'ntof_pass1/d_b/line_kw/measure_D_{lab}.csv'
    if not f.exists(): continue
    R=pd.read_csv(f); q=R[(R.partner.isin(['A','B']))&(R.miss_max==60)&(R.point=='D fitted p0')&(R.depth==R.partner.map({'A':'time','B':'mid'}))&(R.lever_min==R.partner.map({'A':250.,'B':0.}))]; print(lab); print(q[['partner','partner_strict','view','n','ratio','err']].round(3).to_string(index=False))
