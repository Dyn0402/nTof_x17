"""liq.py -- share of hard bar pulses with a pulse (> 10 / 30 mV) in the liquid of the same arm, against time (data only; model-free: does the topology change while the missing fraction falls?) -> liq.csv"""
from lib import *; R=[]
for per,r in dict(none=224345,B4C=224450,**{'3He':224457}).items():
    z=np.load(f'p_{r}.npz'); p=z['P']; ms=(p['tof']-np.median(p['tf'][p['tf']!=0]))/1e6
    for A in 'ABCD':
        k=p['arm']=='ABCD'.index(A); L=p[k&(p['liq']==1)]; KL=L['bunch']*1e9+L['tof']; o=np.argsort(KL); KL=KL[o]; mL=L['mV'][o]
        for d in(1,2):
            b=A+str(d); q=k&(p['liq']==0)&(p['det']==d)&(ms>1.01)&(ms<20); E=inv(p['mV'][q],GN[per,b]*P.k[b],P.c[b]*GN[per,b]); K=p['bunch'][q]*1e9+p['tof'][q]; T=ms[q]; h=(E>3)&(E<7); K,T=K[h],T[h]
            if len(KL)<100: continue
            for th in(10,30):
                kl=KL[mL>th]; f=lambda s,w:(np.searchsorted(kl,K+s+w)-np.searchsorted(kl,K+s-w)>0); 
                g=[f(s,4).sum() for s in range(-80,81,4)]; c=-80+4*int(np.argmax(g)); on=f(c,15); off=sum(f(c+s,15).astype(float) for s in(-300,-200,200,300))/4
                for a,e in((1.01,3),(3,6),(6,11),(11,20)): u=(T>=a)&(T<e); R.append(dict(per=per,bar=b,th=th,t0=a,n=u.sum(),on=on[u].sum(),off=off[u].sum()))
R=pd.DataFrame(R); R.to_csv('liq.csv',index=False); g=R.groupby(['th','per','t0'])[['n','on','off']].sum(); g['share%']=100*(g.on-g.off)/(g.n-g.off); g['err']=100*np.sqrt(g.on+g.off/4)/g.n; print(g.round(2).to_string())
