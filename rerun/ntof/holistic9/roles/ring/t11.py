from t1 import *
w=data(); w['vy']=w.Vy+35; w=w[~w.gr]; w['a2l']=w.arm2
f=pd.read_parquet('mod_full.parquet'); f['a2l']=np.where(f.t==f.pair.str[0],f.pair.str[1],f.pair.str[0]); W=pd.read_parquet('full.parquet',columns=['id','w_uni','w_old','w_new']).drop_duplicates('id'); f=f.merge(W,left_on='rid',right_on='id',how='left',suffixes=('','_')); print('unmatched b12',f.w_new[f.kind=='b12'].isna().mean()); f[['w_uni','w_old','w_new']]=f[['w_uni','w_old','w_new']].fillna(1.)
m=model(); T=dict(A=.987,B=1.054,C=.981,D=.917); TU=dict(A=.905,B=1.225,C=1.23,D=.944)   # triggers per decay, corrected / old births
f['nw']=f.w*f.w_new/f.t.map(T); f['ow']=f.w; f['uw']=f.w*f.w_uni/f.t.map(TU); f.loc[f.kind!='b12',['nw','uw']]=np.nan; f['nw']=f.nw.fillna(f.w); f['uw']=f.uw.fillna(f.w)
R=((0,20),(20,60),(60,150)); z=lambda q,a,b:(q.doca<20)&(q.vy.abs()<45)&(q.vax>=a)&(q.vax<b); er=lambda q,c:(q.groupby('rid')[c].sum()**2).sum()**.5
for a,b in R+((0,150),):
    for l in ('all','A','B','C','D'):
        g=lambda q:q[z(q,a,b)&((q.a2l==l)|(l=='all'))]; o=[f'{a}-{b}',l,'data',len(g(w)),'main(uniform,9e7) %.1f'%g(m).w.sum()]; y=g(f); o+=['%s %.1f+-%.1f'%(n,y[c].sum(),er(y,c)) for n,c in (('uni','uw'),('old','ow'),('new','nw'))]; print(*o)
print('no cut, by second arm'); 
for l in 'ABCD': y=f[f.a2l==l]; print(l,(w.a2l==l).sum(),'main %.0f'%m.w[m.a2l==l].sum(),*['%s %.0f+-%.0f'%(n,y[c].sum(),er(y,c)) for n,c in (('uni','uw'),('old','ow'),('new','nw'))])
