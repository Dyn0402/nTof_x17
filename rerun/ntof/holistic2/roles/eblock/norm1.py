import pandas as pd
T=pd.read_csv('table1_runs.csv')
for v in ('W','lo','hi'):
    L=T[T.lo>=24].groupby(['arm','key'])['acc_'+v].mean(); T['a_'+v]=T['acc_'+v]/[L[k] for k in zip(T.arm,T.key)]
G=T.groupby(['arm','cls','lo','hi']).agg(mean=('a_W','mean'),std=('a_W','std'),n=('a_W','size'),low=('a_lo','mean'),high=('a_hi','mean')).reset_index(); G.round(3).to_csv('table1_norm.csv',index=False)
if __name__=='__main__':
    for a in 'ACD':
        for c in ('ded','par'):
            for n in ('mean','std','low','high'): print(' %s %s %-5s '%(a,c,n)+' '.join('%5.2f'%v for v in G[(G.arm==a)&(G.cls==c)&(G.lo<12)][n]))
    q=T[(T.cls=='ded')&T.lo.isin([4,5,6,7])&(T.arm!='D')]; print(q.pivot_table(index='key',columns=['arm','lo'],values='a_W').round(2).to_string())
    print(T[T.lo>=24].groupby('arm')[['acc_W','acc_lo','acc_hi']].mean())
