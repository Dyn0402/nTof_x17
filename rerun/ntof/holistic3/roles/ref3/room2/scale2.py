"""scale2.py -- three tests of the scale. (1) 1.1-3 MeV with templates of the room simulation of the same target (H capture by place + rest) ; (2) the hard end alone, 4-9 MeV, shape only; (3) the 2.2 MeV step in time slices. All relative to escale's k; saturation scaled with the gain."""
import sys,numpy as np,pandas as pd; sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic2/escale'); import ll; from ll import mv,smear,nnls2
P=pd.read_csv(ll.H+'tables/plastic.csv').set_index('bar'); G=pd.read_csv('gains_c.csv').set_index(['per','bar']).H; RUN=dict(none=224345,B4C=224450,**{'3He':224457},prod=224570); SM=dict(none='jn',B4C='b4h',**{'3He':'w20'},prod='w20'); rng=np.random.default_rng(5); out=[]
hy=np.maximum(ll.light(np.concatenate([ll.bars(ll.sim(q)[0],emin=.3) for q in('h_plas','h_liq','h_board','h_near')])),1e-3); hy=rng.choice(hy,120000,replace=False)
def fit(AE,y,k0,c,b,T,lo,hi,kk,tails,freeres):
    from scipy.stats import norm
    ks=kk*np.linspace(.8,1.25,46); best=[]
    for f in (np.arange(.85,1.31,.09) if freeres else (1.,)):
        t=[(smear(e,rng.normal(size=len(e)),P.a[b]*f,P.b[b]*f),w) for e,w in T]
        for g in ks:
            k=k0*g; u,v=np.searchsorted(AE,[mv(lo,k,c),mv(hi,k,c)]); s=max((v-u)//14,1); v=u+(v-u)//s*s; ed=AE[u:v+1:s]; d=np.add.reduceat(y[u:v],np.arange(0,v-u,s)); e=np.sqrt(ed[1:]*ed[:-1])/k; X=[np.histogram(mv(q,k,c),ed,weights=w)[0] for q,w in t]+[np.diff(ed)*np.exp(-e/x) for x in tails]; vX=(.03*d)**2+d+1; co,c2=nnls2(d,vX,X); best.append((c2/(len(d)-len(X)-1),g,f))
    return min(best)
for per,r in RUN.items():
    z=np.load(f'r_{r}.npz'); TE,AE=z['TE'],z['AE']; x=dict(np.load(f'sim_{SM[per]}.npz')); q=(x['t']>1e6)&(x['t']<20.4e6)&(x['kind']!=3); isH=(x['kind']==1)&(x['Z']==1)
    for b in ll.BARS:
        H=z['H_'+b]; I=lambda a,c:H[np.searchsorted(TE,a):np.searchsorted(TE,c)].sum(0); y=I(1.0079,20.2); g=G[per,b] if (per,b)!=('none','B1') else .15; c=P.c[b]*g; al=lambda m:(x['e'][m],x['w'][m]); d=dict(per=per,bar=b,line=G[per,b])
        a=fit(AE,y,P.k[b],c,b,[al(q&isH),al(q&~isH)],1.1,3.,g,(),True); d.update(room=a[1],c_room=a[0]); a=fit(AE,y,P.k[b],c,b,[al(q&~isH)],4.,9.,g,(),False); d.update(hard=a[1],c_hard=a[0])
        for n,(u,v) in enumerate(((1.0,1.6),(1.6,3.2),(3.2,8),(8,20))): a=fit(AE,I(u,v),P.k[b],c,b,[(hy,np.ones(len(hy)))],1.1,3.,g,(.7,3.),False); d[f't{n}']=a[1]
        out.append(d)
R=pd.DataFrame(out); R.to_csv('scale2.csv',index=False); print(R.round(3).to_string()); N=R.set_index(['per','bar']); 
for k in('room','hard','t0','t1','t2','t3'): N[k]=N[k]/np.where(N.index==('none','B1'),N.t2,N.line)
print(N.groupby('per')[['room','hard','t0','t1','t2','t3']].agg(['mean','std']).round(3).to_string())
