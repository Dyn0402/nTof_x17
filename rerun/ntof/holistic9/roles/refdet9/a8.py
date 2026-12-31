"""a8: X-ray points per 1e5: which events carry the 'near' weight, and the data count with and without that subtraction"""
import pandas as pd,numpy as np,os
os.chdir('/media/ucla/work/ntof_pass2/holistic3/second'); P=pd.read_parquet('sim_pairs.parquet'); Q=pd.read_parquet('simold_pairs.parquet'); print(P.columns.tolist(),len(P),P.kind.value_counts().to_dict(),Q.kind.value_counts().to_dict() if 'kind' in Q else Q.columns.tolist())
for a in 'AC':
    for n,d in (('new',P),('old',Q)):
        z=d[(d.arm==a)&(d[['f1','f2']].max(axis=1)>=.85)]
        for k,g in z.groupby('kind') if 'kind' in z else [('?',z)]: print(a,n,k,'rows',len(g),'sum w %.1f +- %.1f'%(g.w.sum(),(g.w**2).sum()**.5),'distinct events',g.drop_duplicates([c for c in ('file','event','eventID','seed') if c in g]).shape[0],'largest weights',np.sort(g.w)[-5:].round(1))
