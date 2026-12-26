"""wall.py -- wall groups (sum of both ends): local scale mV/MeV from (1) the 478 keV Compton step (B4C run 224450, 3He run 224457 as background shape), (2) single gammas of captures (2.2 MeV + hard) in the 3He run and in production,
(3) late 12B coincidences, (4) muon peak of run_149. Light: Birks x cosh(v/lambda) of the end sum. Pearson-III photon statistics. -> wall_fit.csv, red/wsum.npz"""
from stage1 import *; from wsum import sums
LAM=dict(A=550.,B=800.,C=900.,D=900.); rng=np.random.default_rng(5); B=np.exp(np.arange(np.log(5),np.log(500),.04)); inv_s={v:k for k,v in SIM.items()}
def wl(a,g,arm=None,emin=.03):
    i=17+3*g; k=a[:,i]>emin
    if arm is not None: k&=a[:,1]==arm
    x=a[k]; return x[:,i+1]/.952, x[:,i+2]/x[:,i], x
def L(a,g,A,arm=None):
    q,v,x=wl(a,g,arm); return q*np.cosh(np.clip(v,-260,260)/LAM[A])/1.03,x
def fitk(y,v,ed,Ts,k0,extra=None,b=.05):
    zz=[rng.normal(size=(3,len(t))) for t in Ts]
    def mod(p): return [hist((p[0]*smear(t,z,p[1],b)).ravel(),ed,3) for t,z in zip(Ts,zz)]+(extra or [])
    def c2(p):
        if not(.4*k0<p[0]<2*k0 and .01<p[1]<.4): return 1e9
        T=mod(p); c,_=nnls2(y,v,T); return nnls2(y,v+sum(q*q*t for q,t in zip(c,T[:len(Ts)]))/3,T)[1]
    r=min((minimize(c2,[k0*f,s],method='Nelder-Mead',options=dict(xatol=.02,fatol=.1,initial_simplex=[[k0*f,s],[k0*f*1.08,s],[k0*f,s*1.5]])) for f in(.85,1.,1.15) for s in(.06,.14)),key=lambda r:r.fun); return r.x[0],r.x[1],r.fun
if __name__=='__main__':
    bc=sim('b_cap')[0]; hw=np.concatenate([sim('h_plas')[0],sim('h_liq')[0],sim('h_board')[0],sim('h_near')[0]]); hd=sim('hard_board','hard_near','hard_front')[0]; b12=sim('b12_[0-9]')[0]; b12=b12[b12[:,[3,10]].max(1)>3.2]
    S4=sums(pd.read_parquet(H+'red/wall_224450.parquet')); S3=sums(pd.read_parquet(H+'red/wall_224457.parquet')); PR=[]
    for r in('run_100_stat090_0012','run_118_stat090_0004','run_88_stat090_0004'):
        d=pd.read_parquet(O+f'scint/pulses/{r}.parquet',columns=['fam','arm','ch','bunch','tof','t','amp'],filters=[('fam','==',0),('t','>',2.),('t','<',12.)]); PR.append(sums(d))
    P100={k:tuple(np.concatenate([p[k][i] for p in PR]) for i in(0,1)) for k in S3}; WM=pd.read_csv('/media/dylan/data/x17/calorimetry/wp/wall_mip.csv'); R=[]
    for a in ARM:
        for g in range(4):
            n=f'{a}{g+1}'; k0=KW[n]; h4,h3,hp=[hist(s[n][0]+s[n][1],B).astype(float) for s in(S4,S3,P100)]; r=dict(grp=n)
            m=(B[:-1]>.2*k0)&(B[1:]<.55*k0); i=np.where(m)[0]; ed=B[i[0]:i[-1]+2]; t,_=L(bc,g,a); r['k478'],r['a478'],r['x478']=fitk(h4[m],h4[m]+(.03*h4[m])**2+1,ed,[t],k0*.95,[h3[m]]); r['x478']/=m.sum()-4
            th=L(hw,g,a)[0]; thd=L(hd,g,a)[0]
            for lab,h in(('224457',h3),('prod',hp)): m=(B[:-1]>.3*k0)&(B[1:]<2.5*k0); i=np.where(m)[0]; ed=B[i[0]:i[-1]+2]; r['kg_'+lab],r['ag_'+lab],x=fitk(h[m],h[m]+(.03*h[m])**2+1,ed,[th,thd],k0); r['xg_'+lab]=x/(m.sum()-4)
            c=CA[(CA.arm==ARM.index(a))&((CA.p1>1.1*EP[a+'1'])|(CA.p2>1.1*EP[a+'2']))]; o=CO[(CO.arm==ARM.index(a))&((CO.p1>1.1*EP[a+'1'])|(CO.p2>1.1*EP[a+'2']))]; f=lambda c:c[f's{g}'].to_numpy()[c[SC].to_numpy().argmax(1)==g]; fo=nb*38/CO.ms_total.iloc[0]; h=hist(f(c),B).astype(float); hc=hist(f(o),B)*fo
            t,x=L(b12,g,a,inv_s[ARM.index(a)]); mx=x[:,[17,20,23,26]].argmax(1)==g; lo=max(1.2*EW[n],.45*k0); m=(B[:-1]>lo)&(B[1:]<2.6*k0); i=np.where(m)[0]; ed=B[i[0]:i[-1]+2]; r['k12B'],r['a12B'],xx=fitk((h-hc)[m],(h+hc*fo)[m]+(.03*h[m])**2+1,ed,[t[mx]],k0); r['x12B']=xx/(m.sum()-3)
            q=WM[(WM.arm==a)&(WM.grp==g)]; r['kmu']=q.mpv.iloc[0]/.472 if len(q) else np.nan; r['emu']=q.mpv_err.iloc[0]/.472 if len(q) else np.nan; r['edge_mV']=EW[n]; R.append(r); print({k:round(v,3) if not isinstance(v,str) else v for k,v in r.items()},flush=True)
    R=pd.DataFrame(R); R.to_csv(H+'wall_fit.csv',index=False); print(R.round(2).to_string())
