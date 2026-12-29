"""coin.py -- share of hard (3-7) and soft (1-1.75) bar pulses with a second pulse > .8 MeV: other bar of the arm (same), any bar of another arm (other); 1-11 ms; data (raw tof, +-14 ns round the peak, shifted windows subtracted) and Geant4 -> coin.csv"""
from lib import *
T0,T1=1.01,11.; TH=.8; R=[]; CL=dict(hard=(3,7),soft=(1,1.75)); FILE=dict(none=224345,B4C=224450,**{'3He':224457})
for per,r in FILE.items():
    if not os.path.exists(f'p_{r}.npz'): continue
    z=np.load(f'p_{r}.npz'); p=z['P']; p=p[p['liq']==0]; p=p[np.isin(p['bunch'],z['bunches'][:,0])]; ms=(p['tof']-np.median(p['tf'][p['tf']!=0]))/1e6; p=p[(ms>T0)&(ms<T1)]; bi=np.array([BARS.index('ABCD'[a]+str(d)) if d in(1,2) else -1 for a in range(4) for d in range(4)])[p['arm']*4+p['det']] if p['det'].max()<4 else None
    E=np.zeros(len(p))
    for i,b in enumerate(BARS): k=bi==i; E[k]=inv(p['mV'][k],GN[per,b]*P.k[b],P.c[b]*GN[per,b])
    k=(E>.8)&(bi>=0); K=p['bunch'][k]*1e9+p['tof'][k]; E=E[k]; B=bi[k]; L=[(lambda o:(K[B==i][o],E[B==i][o]))(np.argsort(K[B==i])) for i in range(8)]
    for c,(lo,hi) in CL.items():
        tot={'same':[0,0,0],'other':[0,0,0]}; n=0
        for i in range(8):
            q=L[i][0][(L[i][1]>lo)&(L[i][1]<hi)]; n+=len(q)
            for j in range(8):
                if j==i or not len(L[j][0]): continue
                a=np.searchsorted(L[j][0],q-300); d=[]
                for s in range(12): x=np.minimum(a+s,len(L[j][0])-1); y=L[j][0][x]-q; d.append(y[(np.abs(y)<300)&(a+s<len(L[j][0]))])
                d=np.concatenate(d); h=np.histogram(d,np.arange(-60,61,4))[0]; c0=-58+4*h.argmax() if h.max()>30+3*np.median(h) else 0.; c0=np.median(d[np.abs(d-c0)<12]) if (np.abs(d-c0)<12).sum()>5 else 0
                on=(np.abs(d-c0)<14).sum(); off=((np.abs(d-c0)>60)&(np.abs(d-c0)<200)).sum()*28/280; g='same' if BARS[i][0]==BARS[j][0] else 'other'; tot[g][0]+=on-off; tot[g][1]+=on+off*.1
                if c=='hard' and per=='3He' and i in(0,2): print(BARS[i],BARS[j],'offset',round(float(c0),1),on,round(off,1))
        for g in tot: R.append(dict(src='data',per=per,cl=c,g=g,share=tot[g][0]/n,err=tot[g][1]**.5/n,n=n))
rng=np.random.default_rng(3)
def mcshare(x,name,per,sel=None):
    k=(x['ms']>T0)&(x['ms']<T1); x={a:b[k] for a,b in x.items()}; key=x['job'].astype(np.int64)*(1<<34)+x['ev']; o=np.lexsort((x['t'],key)); x={a:b[o] for a,b in x.items()}; key=key[o]; N=len(key); e=np.zeros((N,2))
    for i,b in enumerate(BARS): q=(x['arm']=='DBAC'.index(b[0])); q&=x['p'][:,int(b[1])-1]>1e-3; v=x['p'][q,int(b[1])-1]; e[q,int(b[1])-1]=smear(v,rng.normal(size=q.sum()),P.a[b],P.b[b])
    oth=np.zeros(N,bool); m=e.max(1)
    for s in range(1,6):
        u=(key[s:]==key[:-s])&(np.abs(x['t'][s:]-x['t'][:-s])<20)&(x['arm'][s:]!=x['arm'][:-s]); oth[:-s]|=u&(m[s:]>TH); oth[s:]|=u&(m[:-s]>TH)
    for c,(lo,hi) in CL.items():
        S={'same':[0,0],'other':[0,0]}; W0=W2=0
        for i in(0,1):
            h=(e[:,i]>lo)&(e[:,i]<hi); 
            if sel is not None: h&=sel(x)
            w=x['w']*np.where(x['kind']==1,LU[x['Z'],np.minimum((e[:,i]*2).astype(int),23)],1.); W0+=w[h].sum(); W2+=(w[h]**2).sum(); S['same'][0]+=w[h&(e[:,1-i]>TH)].sum(); S['other'][0]+=w[h&oth].sum()
        for g in S: f=S[g][0]/max(W0,1e-9); R.append(dict(src=name,per=per,cl=c,g=g,share=f,err=(max(f*(1-f),0)*W2)**.5/max(W0,1e-9),n=W0))
if __name__=='__main__':
    for per in('none','B4C','3He'): mcshare(loadmc(per),'G4',per)
    for z,nm in((13,'Al'),(26,'Fe'),(29,'Cu'),(24,'Cr'),(28,'Ni')): mcshare(loadmc('3He'),'G4 '+nm,'3He',lambda x,z=z:(x['Z']==z)&(x['kind']==1))
    r=pd.DataFrame(R); r.to_csv('coin.csv',index=False); print(r.round(4).to_string())
