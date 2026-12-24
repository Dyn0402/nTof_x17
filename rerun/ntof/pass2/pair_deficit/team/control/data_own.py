import pandas as pd, pyarrow.parquet as pq, numpy as np
t=pq.read_table('tracks.parquet',columns=['ev','arm','ms','g','gated_reco','coinc_A','coinc_B','coinc_C','coinc_D','wall_A','wall_B','wall_C','wall_D','arms_lit','n_coinc_arms','tanx','tany','x_local','y_local'],filters=[('ms','>=',25.),('g','=',True)]).to_pandas()
t['arm']=t.arm.astype(str)
for a in 'ABCD':
    d=t[t.arm==a]; print(a,len(d),{f'coinc_{b}':round(float(d[f'coinc_{b}'].astype(float).mean()),3) for b in 'ABCD'},{f'wall_{b}':round(float(d[f'wall_{b}'].astype(float).mean()),3) for b in 'ABCD'}, d.n_coinc_arms.value_counts(normalize=True).round(3).to_dict())
M=t.groupby(['ev','arm']).size().unstack(fill_value=0); F=t.groupby('ev')[['coinc_A','coinc_B','coinc_C','coinc_D']].first().astype(float)
print('P(track in second | first arm track AND first arm fired AND only that arm fired)')
for a in 'ACD':
    s=(M[a]>0)&(F[f'coinc_{a}']==1)&(F.sum(axis=1)==1); print(a,s.sum(),{b:(round(100*float((M[b][s]>=(2 if a==b else 1)).mean()),3)) for b in 'ABCD'})
    s=(M[a]>0)&(F[f'coinc_{a}']!=1); print('  not own',s.sum(),{b:(round(100*float((M[b][s]>=(2 if a==b else 1)).mean()),3)) for b in 'ABCD'})
