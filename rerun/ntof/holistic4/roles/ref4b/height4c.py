"""height4c.py -- claim 3, own fit (height4b.py was unusable: its flat side band leaves the wide capture background in): height where the track crosses the capsule plane, 3 rows of the chamber, |px| < 15 mm. Poisson fit: late sample (free size) + shifted Geant4 captures + side-band shape 45-90 mm (free size, own factor per row). Late: shifted Geant4 12B + side band. Errors: bootstrap of data and of simulated captures. -> height4c.csv"""
import numpy as np,pandas as pd,sys,os; from scipy.optimize import nnls; import caps as K
sys.path.insert(0,'../captrk'); import height as HT
os.chdir('../captrk'); SI={a:(HT.simh('simtrk.parquet',a,3)[0],HT.simh('simb12.parquet',a,2)[0]) for a in 'AC'}; os.chdir('../ref4b')
d=pd.read_parquet(K.C+'trk.parquet',columns=['tag','event_id','arm','x_local','y_local','tanx','tany','ms','nrun','intensity_e10','trig_this_arm','point_like','q_total']); d=d[(d.arm!='D')&~d.point_like&d.trig_this_arm&(d.intensity_e10>50)&(d.ms>=4)&(d.ms<74)]
B=np.arange(-140,81,5.); hc=(B[1:]+B[:-1])/2; S=np.arange(-16,16.1,1.); O=[]; rng=np.random.default_rng(3); ROW=np.array([-200,-110,-60,-20,20,60,200.]); nr=len(ROW)-1
H=lambda v,y:np.histogram2d(v,y,(ROW,B))[0]
def fit(D,fixed,T,bg):
    """columns: fixed templates (one factor each), T shifted (one factor), bg one factor per row; returns best shift"""
    W=1/np.sqrt(np.maximum(D,4)).ravel(); C=[]
    for s in S:
        Ts=np.array([np.interp(hc-s,hc,r) for r in T]); cols=[f.ravel() for f in fixed]+[Ts.ravel()]+[np.where(np.arange(nr)[:,None]==i,bg,0).ravel() for i in range(nr)]; A=np.array(cols).T; n=np.linalg.norm(A*W[:,None],axis=0)+1e-9; _,r=nnls(A*W[:,None]/n,D.ravel()*W); C.append(r*r)
    C=np.array(C); i=np.clip(C.argmin(),2,len(S)-3); p=np.polyfit(S[i-2:i+3],C[i-2:i+3],2); return -p[1]/2/p[0],C.min()
for a in 'AC':
    g=d[d.arm==a].sort_values('q_total',ascending=False).drop_duplicates(['tag','event_id']); px=g.x_local-K.ZM*g.tanx; g=g.assign(m=(px-np.median(px[g.ms>40])).abs(),y=g.y_local-K.ZM*g.tany); g=g[g.m<90]
    c,b=[z[z.m<15] for z in SI[a]]; Tc,Tb=H(c.v,c.h),H(b.v,b.h)
    # closure: simulated captures seen through the 12B template tell the size of the correction
    print(a,'capture sample fitted with the 12B template: shift %.1f mm (chi2 %.0f)'%fit(Tc/3,[],Tb,np.ones_like(Tc)*1e-3))
    for h in('all','even','odd'):
        q=g if h=='all' else g[(g.nrun%2)==(h=='odd')]; f=lambda lo,hi,q=q:(lambda z:(H(z.y_local[z.m<15],z.y[z.m<15]),H(z.y_local[z.m>45],z.y[z.m>45])+.01))(q[(q.ms>=lo)&(q.ms<hi)]); L,BL=f(40,74); s0,c0=fit(L,[],Tb,BL)
        for lo,hi in((4,8),(8,12),(4,12),(8,25)):
            D,BG=f(lo,hi); s1,c1=fit(D,[L],Tc,BG); r=[]
            for _ in range(16 if h=='all' else 6): r.append(fit(rng.poisson(D).astype(float),[L],rng.poisson(Tc/3/4)*12.,rng.poisson(BG)+.01)[0])
            O.append(dict(arm=a,half=h,lo=lo,hi=hi,b12=-35+s0,cap=-35+s1,gap=s1-s0,err=np.std(r),chi2=c1,ndf=D.size-nr-3)); print({k:(round(float(v),2) if not isinstance(v,str) else v) for k,v in O[-1].items()},flush=True)
O=pd.DataFrame(O); O.to_csv('height4c.csv',index=False)
for lo,hi in((4,8),(8,12),(4,12),(8,25)): z=O[(O.half=='all')&(O.lo==lo)&(O.hi==hi)]; w=1/z.err**2; print(lo,hi,'A+C gap %.2f +- %.2f'%((z.gap*w).sum()/w.sum(),w.sum()**-.5))
