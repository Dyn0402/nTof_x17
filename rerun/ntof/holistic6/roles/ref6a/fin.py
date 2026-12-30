"""fin.py -- final expectation of the four rings: neigh's 12B + Al, crossing from bd.parquet (or neigh's), unrelated, beam-off; p-values with toys. Rule from the board: no scale factor in the main case."""
import numpy as np,pandas as pd,sys; g=np.random.default_rng(3); NT=200000; RB=[0,20,60,100,150]; R=pd.read_parquet('../neigh/nb4.parquet'); C=pd.read_parquet('bd.parquet'); C=C[C.vax<150]; seen=dict(all=[35,143,78,39],D=[27,88,57,33],noD=[8,55,21,6]); un=np.array([2.03,3.66,.82,.07]); cos=dict(all=np.array([0,.18,.66,.66]),D=np.array([0,.18,.66,.66]),noD=np.zeros(4))
P=pd.read_parquet('../neigh/obs.parquet'); P=P[P.off]
def h(z,w=None): return np.histogram(z.vax,RB,weights=z.w if w is None else w)[0]
def er(z): z=z.assign(r=pd.cut(z.vax,RB,right=False,labels=False)); return np.sqrt((z.groupby(['r','id']).w.sum()**2).groupby('r').sum().reindex(range(4)).fillna(0).to_numpy())
def test(n,m,e,common):
    lam=np.clip(1+g.normal(size=(NT,1))*common,.1,None); mt=np.clip((m+g.normal(size=(NT,4))*e)*lam,.02,None); y=g.poisson(mt).astype(float); dev=lambda y,m:(2*(m-y+y*np.log(np.maximum(y,1e-9)/m))); f0=lambda y:(lambda mm:dev(y,mm).sum(-1))(m*(y.sum(-1,keepdims=True)/m.sum())); fa=lambda y:dev(y,m).sum(-1); n=np.array(n,float)
    one=[min((y[:,i]<=n[i]).mean(),(y[:,i]>=n[i]).mean()) for i in range(4)]; return dict(shape=(f0(y)>=f0(n)).mean(),absolute=(fa(y)>=fa(n)).mean(),rings=np.round(one,4))
for grp in ('all','D','noD'):
    s=lambda z:z if grp=='all' else z[z.pair.str.contains('D')==(grp=='D')]; r,c,p=s(R),s(C),s(P); b=r[r.kind=='b12']; a=r[r.kind.isin(['al','alm1','ale1'])]; x=r[r.kind=='cross']; u=-np.histogram(p.vax,RB,weights=p.wt)[0]
    for nm,cr,ec in (("neigh's crossing",h(x),np.hypot(er(x),.3*h(x))),('births in all counters',h(c),np.hypot(er(c),.2*h(c)))):
        for k,kn in ((1.,'as neigh'),(1.11,'x 1.11')):
            m=k*(h(b)+h(a))+cr+u+cos[grp]; e=np.sqrt((k*er(b))**2+(.5*h(a))**2+ec**2); print(grp,'|',nm,'|',kn,'| exp',m.round(1),'+-',e.round(1),'seen',seen[grp],'|',test(seen[grp],m,e,.10 if k==1 else .08))
    s_,es_=np.load('scale.npy'); m=h(b)+h(a)+s_*h(c)+u+cos[grp]; e=np.sqrt(er(b)**2+(.5*h(a))**2+(s_*er(c))**2+(es_*h(c))**2); print(grp,'| crossing x %.1f (post hoc) | exp'%s_,m.round(1),'+-',e.round(1),'seen',seen[grp],'|',test(seen[grp],m,e,.10))
