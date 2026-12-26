"""wall2.py -- walls, second step: resolution fixed to the 478 keV fit (a from wall_fit.csv), so that every sample has one free scale. Also the 3He run / production gain ratio from the measured spectra alone. -> wall_fit2.csv"""
import wall as W; from wall import *
from scipy.optimize import minimize_scalar
def fit1(y,v,ed,Ts,k0,a,b=.05,extra=None):
    zz=[rng.normal(size=(3,len(t))) for t in Ts]
    def c2(k):
        T=[hist((k*smear(t,z,a,b)).ravel(),ed,3) for t,z in zip(Ts,zz)]+(extra or []); c,_=nnls2(y,v,T); return nnls2(y,v+sum(q*q*t for q,t in zip(c,T[:len(Ts)]))/3,T)[1]
    g=np.linspace(.65,1.4,31)*k0; x=np.array([c2(k) for k in g]); i=int(np.clip(x.argmin(),2,len(g)-3)); p=np.polyfit(g[i-2:i+3],x[i-2:i+3],2); km=-p[1]/2/p[0] if p[0]>0 else g[i]; s=max(x.min()/max(len(y)-2-len(Ts),1),1); return km,(np.sqrt(s/p[0]) if p[0]>0 else np.nan),x.min()/(len(y)-1-len(Ts))
if __name__=='__main__':
    F=pd.read_csv(H+'wall_fit.csv').set_index('grp'); hw=np.concatenate([sim(q)[0] for q in('h_plas','h_liq','h_board','h_near')]); hd=sim('hard_board','hard_near','hard_front')[0]; b12=sim('b12_[0-9]')[0]; b12=b12[b12[:,[3,10]].max(1)>3.2]
    S3=sums(pd.read_parquet(H+'red/wall_224457.parquet')); PR=[]
    for r in('run_100_stat090_0012','run_118_stat090_0004','run_88_stat090_0004'):
        d=pd.read_parquet(O+f'scint/pulses/{r}.parquet',columns=['fam','arm','ch','bunch','tof','t','amp'],filters=[('fam','==',0),('t','>',2.),('t','<',12.)]); PR.append(sums(d))
    R=[]
    for a in ARM:
        for g in range(4):
            n=f'{a}{g+1}'; k0=F.k478[n]; res=F.a478[n]; r=dict(grp=n,k478=k0,a=res,kmu=F.kmu[n],emu=F.emu[n]); h3=hist(S3[n][0]+S3[n][1],B).astype(float); hp=sum(hist(p[n][0]+p[n][1],B) for p in PR).astype(float)
            c=np.sqrt(B[1:]*B[:-1]); m=(c>40)&(c<250); lg=lambda s:np.interp(np.log(c[m]*s),np.log(c),np.log(np.maximum(hp,1)))
            def q(s): d=np.log(h3[m])-lg(s); w=1/(1/h3[m]+1/hp[m]); d=d-(d*w).sum()/w.sum(); return (d*d*w).sum()
            u=np.linspace(.75,1.3,111); x=np.array([q(s) for s in u]); r['prod/3He']=u[x.argmin()]
            th,thd=L(hw,g,a)[0],L(hd,g,a)[0]
            for lab,h in(('3He',h3),('prod',hp)): m=(B[:-1]>.5*k0)&(B[1:]<2.6*k0); i=np.where(m)[0]; r['kg_'+lab],r['eg_'+lab],r['xg_'+lab]=fit1(h[m],h[m]+(.03*h[m])**2+1,B[i[0]:i[-1]+2],[th,thd],k0,res)
            C=CA[(CA.arm==ARM.index(a))&((CA.p1>1.1*EP[a+'1'])|(CA.p2>1.1*EP[a+'2']))]; Q=CO[(CO.arm==ARM.index(a))&((CO.p1>1.1*EP[a+'1'])|(CO.p2>1.1*EP[a+'2']))]; f=lambda c:c[f's{g}'].to_numpy()[c[SC].to_numpy().argmax(1)==g]; fo=nb*38/CO.ms_total.iloc[0]; h=hist(f(C),B).astype(float); hc=hist(f(Q),B)*fo
            t,x=L(b12,g,a,inv_s[ARM.index(a)]); mx=x[:,[17,20,23,26]].argmax(1)==g; lo=max(1.2*EW[n],.35*k0); m=(B[:-1]>lo)&(B[1:]<2.6*k0); i=np.where(m)[0]; r['k12B'],r['e12B'],r['x12B']=fit1((h-hc)[m],(h+hc*fo)[m]+(.05*h[m])**2+1,B[i[0]:i[-1]+2],[t[mx]],k0,res); R.append(r); print({k:round(float(v),3) if not isinstance(v,str) else v for k,v in r.items()},flush=True)
    R=pd.DataFrame(R); R.to_csv(H+'wall_fit2.csv',index=False)
    for k in('kmu','kg_3He','kg_prod','k12B'): q=(R[k]/R.k478).dropna(); print(k,'/ k478: mean %.3f rms %.3f n %d'%(q.mean(),q.std(),len(q)))
