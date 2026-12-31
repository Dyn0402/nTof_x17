from fit import *
import pyarrow.parquet as pq
s=pd.read_parquet('../hvscan/spans.parquet'); print(s.columns.tolist(),len(s)); print(s.head(2).to_string())
# late tracks per late trigger against q
l=pd.read_parquet('late.parquet'); 
E2=S[(~S.cos)]
for a in 'ACD':
    q=E2[E2.arm==a]; k,t={'A':(.5,10),'C':(.4,6),'D':(.7,5)}[a]; z=np.interp(q.u,gI,Q[KS.index(k),TS.index(t)]); qb=np.interp(l.u[l.arm==a],gI,Q[KS.index(k),TS.index(t)]); print(a,'q quantiles of all late tracks',np.quantile(qb,[.02,.16,.5,.84,.98]).round(2))
