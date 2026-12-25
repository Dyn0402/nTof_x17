"""absg4.py -- Geant4 triggers per nominal pulse at scint's measured MeV edges per bar and wall group -> absg4.csv (12B in the CFRP, captures by volume)"""
from lib import *; import pandas as pd
AR={0:'D',1:'B',2:'A',3:'C'}; PE=dict(A=(3.05,2.87),B=(1.80,2.43),C=(2.11,2.45),D=(2.83,2.20)); WE=dict(A=(.33,.32,.32,.35),B=(.32,.29,.28,.29),C=(.35,.32,.32,.34),D=(.31,.33,.32,.475))
rng=np.random.default_rng(1)
def run(tag,scale=1.):
    fs=sorted(glob.glob(f'{D}../calo/sim/{tag}_*.parquet')); d=pd.concat([pd.read_parquet(f) for f in fs],ignore_index=True); ns=sum(pd.read_parquet(f,columns=['nsim']).nsim.iloc[0] for f in fs); k=np.zeros(len(d),bool)
    sm=lambda x,r:x*(1+r*rng.standard_normal(len(x))/np.sqrt(np.maximum(x,.05)))
    for i,a in AR.items():
        m=(d.arm==i).values; p=(sm(d.pL.values,.06)>=PE[a][0]*scale)|(sm(d.pR.values,.06)>=PE[a][1]*scale); w=np.zeros(len(d),bool)
        for g in range(4): w|=sm(d[f'g{g}'].values,.08)>=WE[a][g]*scale
        k|=m&p&w
    q=d[k]; return q,ns
if __name__=='__main__':
  rows=[]
  for tag,src,norm in(('b12m','12B CFRP (measured pose)',876.),('b12d','12B CFRP (drawn pose)',876.),('lib','captures',None),):
      if not glob.glob(f'{D}../calo/sim/{tag}_*.parquet'): continue
      for sc in(1.,.95,1.05):
          q,ns=run(tag,sc); N=norm if norm else Nn(1e-3,2.); g=[(src,q)] if norm else [('captures capsule Al',q[q.capture_vol.astype(str).str.contains('He3Cap')]),('captures elsewhere in the model',q[~q.capture_vol.astype(str).str.contains('He3Cap')])]
          for s,x in g: rows.append(dict(src=s,edge_scale=sc,**{a:x.weight[x.arm==i].sum()/ns*N for i,a in sorted(AR.items(),key=lambda z:z[1])},total=x.weight.sum()/ns*N,err=(x.weight**2).sum()**.5/ns*N))
  R=pd.DataFrame(rows); R.to_csv(D+'absg4.csv',index=False); print(R.round(2).to_string())
