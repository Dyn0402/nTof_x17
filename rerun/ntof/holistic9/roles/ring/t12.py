from t1 import *
w=data(); w['vy']=w.Vy+35; w=w[~w.gr]; w['a2l']=w.arm2; L=lambda f:pd.read_parquet(f).assign(a2l=lambda m:np.where(m.t==m.pair.str[0],m.pair.str[1],m.pair.str[0])); r,u=L('mod_r2.parquet'),L('mod_u2.parquet')
T=dict(A=.905,B=1.225,C=1.23,D=.944); r2=r.copy(); k=r2.kind=='b12'; r2.loc[k,'w']=r2.w[k]/r2.t[k].map(T)
z=lambda q,a,b:(q.doca<20)&(q.vy.abs()<45)&(q.vax>=a)&(q.vax<b); er=lambda q:(q.groupby('id').w.sum()**2).sum()**.5
for a,b in ((0,20),(20,60),(60,150),(0,150)):
    for l in ('all','A','B','C','D'):
        g=lambda q:q[z(q,a,b)&((q.a2l==l)|(l=='all'))]; print(f'{a}-{b}',l,'data',len(g(w)),*['| %s %.1f+-%.1f'%(n,g(q).w.sum(),er(g(q))) for n,q in (('main',r),('main own trg',r2),('unturned',u))])
for l in 'ABCD': print('no cut',l,(w.a2l==l).sum(),*['%.0f+-%.0f'%(q.w[q.a2l==l].sum(),er(q[q.a2l==l])) for q in (r,r2,u)])
