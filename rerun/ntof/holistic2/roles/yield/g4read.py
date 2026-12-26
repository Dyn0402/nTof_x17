"""g4read.py -- residual-nucleus cross sections from g4/out_*: sigma_inel x (number of residuals)/N, folded with the EAR2 flux -> g4res.csv, g4res_fold.csv"""
import re,glob,numpy as np,pandas as pd,sys; from fold import E,F,D
R=[]
for f in sorted(glob.glob('g4/out_*.txt')):
    pl,m=re.search(r'out_(\w+?)_(\w+)\.txt',f).groups(); t=open(f,errors='ignore').read()
    for b in re.split(r'The run is',t)[1:]:
        e=re.search(r'neutron of ([\d.]+) (MeV|GeV)',b); 
        if not e: continue
        en=float(e[1])*(1e3 if e[2]=='GeV' else 1); x=re.search(r'neutronInelastic =.*?([\d.]+) (mbarn|barn|mubarn)',b); s=float(x[1])*dict(mbarn=1,barn=1e3,mubarn=1e-3)[x[2]]
        g=b.split('List of generated particles')[1]
        for n in('B12','N12','B13','Li8','Li9','N16','B8','C9','He6','Be11','C10','C11'):
            q=re.search(r'^\s*'+n+r'(?:\[[\d.]+\])?:\s+(\d+)',g,re.M); k=sum(int(z) for z in re.findall(r'^\s*'+n+r'(?:\[[\d.X*]+\])?:\s+(\d+)',g,re.M)); R.append(dict(pl=pl,mat=m,E=en,nuc=n,sig=s*k/1e5))
R=pd.DataFrame(R); R.to_csv('g4res.csv',index=False); print(R[R.nuc.isin(['B12','N12','Li8','Li9','N16'])].pivot_table(index=['mat','E'],columns=['nuc','pl'],values='sig').round(3).to_string())
r=[]
for k,g in R.groupby(['mat','pl','nuc']):
    g=g.sort_values('E'); s=np.interp(np.log(E),np.log(g.E),g.sig,left=0,right=g.sig.iloc[-1]); L=np.log(E); r.append(dict(mat=k[0],pl=k[1],nuc=k[2],nmax=g.E.max(),fold=(F*s*D)[E<1500].sum(),I=(s*D)[(E>13)&(E<1e4)].sum()))
r=pd.DataFrame(r); r.to_csv('g4res_fold.csv',index=False); print(r.pivot_table(index=['mat','nuc'],columns='pl',values='fold').map('{:.3g}'.format).to_string())
