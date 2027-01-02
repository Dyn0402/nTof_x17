"""trk.py <h|n> -- per time bin and arm: crossing electrons, pointing electrons (true line, and smeared with 20 mrad: within 20 mm of the capsule axis, |height| < 45 mm), wall and plastic group rates, arm triggers with and without a pointing track, and two-arm pairs of the same primary. -> trk_<t>.csv"""
import sys; from occlib import *
t=sys.argv[1]; g,d,N=load(t); TB=np.array([1,1.42,2.6,4.5,7,10,15,22,33,50,100,200,400,1000.]); rng=np.random.default_rng(3); per={'h':'pre','n':'none'}[t]
d=d[d.t<1000].copy(); d['mV']=0.; G_=np.array(list(G))
for a in range(4):
    for k in range(4): q=(d.arm==a)&(d.det==k); d.loc[q,'mV']=sc.smear_wall_mV(d.e[q].to_numpy(),f'{G[a]}{k+1}',rng) if q.any() else 0
    for b in(0,1): q=(d.arm==a)&(d.det==4+b); d.loc[q,'mV']=sc.smear_mV(d.e[q].to_numpy(),f'{G[a]}{b+1}',rng,period=per) if q.any() else 0
n=G_[d.arm]; wl=d[(d.det<4)&(d.mV>pd.Series(n,d.index).map(AW))]; pl=d[d.det.isin([4,5])&(d.mV>pd.Series(n,d.index).map(PT))]; pe=d[d.det.isin([4,5])&(d.e>5)]
K=['f','ev','arm']; W1=wl.sort_values('t').drop_duplicates(K)[K+['t','W']]; P1=pl.sort_values('t').drop_duplicates(K)[K+['t','W']]
e=g[(g.pdg.abs()==11)&((g.a2-g.b2).abs()>20)&(g.t<1000)].copy(); P,D,L=line(e); D2=D+rng.normal(size=D.shape)*.02; D2/=np.linalg.norm(D2,axis=1)[:,None]; M=P+D*(L/2)[:,None]
for nm,x in(('p0',D),('p1',D2)): a,h=dca_axis(M,x); e[nm]=(a<20)&(np.abs(h)<45)
J=W1.merge(P1,on=K,suffixes=('','p')); J=J[(J.t-J.tp).abs()<.02]; Q=J[K+['t','W']].merge(e[K+['t','p0','p1']],on=K,how='left',suffixes=('','e')); Q['m']=(Q.t-Q.te).abs()<.02; Q['mp']=Q.m&Q.p1.fillna(False).astype(bool); Q=Q.groupby(K).agg(t=('t','first'),W=('W','first'),m=('m','max'),mp=('mp','max')).reset_index()
X=W1.merge(e[K+['t','p1']],on=K,suffixes=('','e')); X=X[((X.t-X.te).abs()<.02)]; XP=X[X.p1].drop_duplicates(K); X=X.drop_duplicates(K); R=[]
pr=Q[Q.mp].merge(XP,on=['f','ev'],suffixes=('1','2')); pr=pr[(pr.arm1!=pr.arm2)&((pr.t1-pr.t2).abs()<.02)] if len(pr) else pr
def rate(x,lo,hi,c='t',w='W',nd=4): k=(x[c]>=lo)&(x[c]<hi); y=x[w][k]; return y.sum()/(hi-lo)/nd,(y**2).sum()**.5/(hi-lo)/nd,int(k.sum())
for lo,hi in zip(TB[:-1],TB[1:]):
    r=dict(t0=lo,t1=hi)
    for nm,x in(('cross',e),('point_true',e[e.p0]),('point',e[e.p1]),('wall',W1),('plas',P1),('plas5',pe),('armtrig',Q),('armtrig_trk',Q[Q.m]),('armtrig_point',Q[Q.mp]),('wall_trk',X),('wall_point',XP)): r[nm],r['e_'+nm],r['n_'+nm]=rate(x,lo,hi)
    if len(pr): r['pair'],r['e_pair'],r['n_pair']=rate(pr,lo,hi,'t1','W1',1)
    R.append(r)
R=pd.DataFrame(R); R.to_csv(f'../trk_{t}.csv',index=False); pd.set_option('display.width',250); print(R[[c for c in R if not c.startswith('e_')]].T.to_string(float_format=lambda x:f'{x:.3g}'))
