"""gainmatch.py -- early configurations against production at MATCHED plastic gain, per arm: rate above p in the peak (4-12 ms) = N * R_ref(p/g), wall gain from the late/median wall amplitude. -> gainmatch.csv"""
from lib import *; import pandas as pd
G={'no target':[224344,224345,224346,224347,224348,224349,224353],'Marex':[224355,224356,224359,224363,224367,224371,224375,224401],'B4C':[224450,224451,224452,224453,224454],'3He 15-16 Jul':[224456,224457,224462,224464,224467],'Pb filter a':[224470],'Pb filter b':[224473,224474],'3He 17-21 Jul':[224490,224502,224510,224520]}
REF=[224540,224548,224570]
def col(rs):
    o=[]; Q=0
    for r in rs:
        if not os.path.exists(f'{D}coinc/pairs_{r}.npz'): continue
        P,dt,bl,q=prep(r)
        if not len(P): continue
        Q+=q.sum()
        for s,sg in((0,1),(150,-1)):
            k=(np.abs(P['dt']-np.array(dt)[P['arm']]-s)<40)&(P['t_us']<20e3); x=P[k]; o.append(np.stack([x['arm'],x['t_us']/1e3,x['w'],x['p'],np.full(len(x),sg)],1))
    return (np.concatenate(o),Q) if o else (None,0)
R,QR=col(REF); X=np.geomspace(50,2000,60)
def curve(d,Q,a,t0,t1,wt):
    k=(d[:,0]==a)&(d[:,1]>=t0)&(d[:,1]<t1)&(d[:,2]>=wt); h=np.histogram(d[k,3],X,weights=d[k,4])[0]; e=np.histogram(d[k,3],X)[0]; return h/Q,np.sqrt(e+1)/Q
if __name__=='__main__':
    from scipy.optimize import minimize_scalar
    rows=[]
    for n,rs in G.items():
        d,Q=col(rs)
        if d is None: continue
        for a in range(4):
            mw=lambda z:np.median(z[(z[:,0]==a)&(z[:,1]>4)&(z[:,3]>PT[a]*.8)&(z[:,2]>WT[a]*1.0)&(z[:,4]>0),2])
            gw=mw(d)/mw(R)
            y,e=curve(d,Q,a,4,12,WT[a]); kr=(R[:,0]==a)&(R[:,1]>=4)&(R[:,1]<12)&(R[:,2]>=WT[a])
            best=(1e99,)
            if (y/e>1).sum()<4: print(n,ARM[a],'no usable rate',y.sum()); continue
            for g in np.geomspace(.1,1.6,120):
                lo=max(50,55*g); h=np.histogram(R[kr,3]*g,X,weights=R[kr,4])[0]/QR; eh=np.sqrt(np.histogram(R[kr,3]*g,X)[0]+1)/QR; m=(X[:-1]>=lo); s2=e**2+eh**2; N=(y*h/s2)[m].sum()/(h*h/s2)[m].sum(); c=((y-N*h)**2/s2)[m].sum()
                if c<best[0]: best=(c,g,N,((h*h/s2)[m].sum())**-.5,m.sum()-2)
            c,g,N,eN,nd=best; r=dict(cfg=n,arm=ARM[a],Q=Q,gain=g,wall_med_ratio=gw,N=N,eN=eN,chi2=c,ndf=nd)
            for (t0,t1) in((1,2),(2,4),(4,8),(8,12),(12,16),(16,20)):
                pe=max(50.,PT[a]*g); y1,e1=curve(d,Q,a,t0,t1,WT[a]); k=X[:-1]>=pe-1; kR=(R[:,0]==a)&(R[:,1]>=t0)&(R[:,1]<t1)&(R[:,2]>=WT[a])&(R[:,3]*g>=X[:-1][k][0]); rr=R[kR,4].sum()/QR; r[f'r{t0}']=y1[k].sum()/rr; r[f'e{t0}']=np.hypot((e1[k]**2).sum()**.5/rr,(kR.sum())**.5/QR/rr*r[f'r{t0}'])
            rows.append(r)
    T=pd.DataFrame(rows); T.to_csv(D+'gainmatch.csv',index=False); print(T.round(3).to_string())
