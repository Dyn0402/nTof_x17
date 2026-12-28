"""chi.py [block] -- shape test per variable: data against scale x simulation (one free scale per chamber) -> chi2"""
import pandas as pd,numpy as np,sys; from scipy.stats import chi2
for b in sys.argv[1:]:
    c=pd.read_csv(f'/media/ucla/work/ntof_pass2/holistic3/second/comp_{b}.csv'); c=c[(c.sim>1.5)]; R=[]
    for (v,a),g in c.groupby(['var','arm'],sort=False):
        k=1.3
        for _ in range(20): w=1/(g.err**2+(k*g.sim_err)**2); k=(w*g.data*g.sim).sum()/(w*g.sim**2).sum()
        x=(w*(g.data-k*g.sim)**2).sum(); n=len(g)-1; R.append(dict(var=v,arm=a,scale=k,chi2=x,n=n,p=chi2.sf(x,n)))
    print(b); print(pd.DataFrame(R).pivot(index='var',columns='arm').round(3).to_string())
