"""early2.py -- (1) time difference of unrelated pairs from event mixing (own single track x silent-arm track, same class, same ms); (2) unrelated rate weighted by run; (3) time method: R=(centre-side*gc/gs)/(ec-es*gc/gs), ec,es from 40-76 ms; (4) second tracks per capture event against Geant4"""
import pandas as pd,numpy as np,os
H=os.path.dirname(os.path.abspath(__file__))+'/'; W2='/media/ucla/work/ntof_pass2/'; KE={'A':.83,'C':.74}; E=np.array([8,10,12,14,18,25,40,76.]); d=pd.read_parquet(H+'early_tracks.parquet'); d=d[(d.ms>=8)]; d['pl']=d.point_like.fillna(False).astype(bool); s=pd.read_parquet(H+'early_silent.parquet'); s=s[s.ms>=8]; s['nrun']=s.run.str[4:].astype(int); d['cl']=(d.intensity_e10>600)*1; s['cl']=(s.intensity_e10>600)*1; rng=np.random.default_rng(2); out=[]; T=pd.read_csv(W2+'holistic4/captrk/pairs_time.csv'); T=T[(T.half=='all')&(T.sel=='all')] ; X=pd.read_csv(W2+'holistic4/captrk/pairs_final.csv'); X=X[(X.half=='all')].set_index(['arm','lo','hi']) ; hh=lambda x,w=None:np.histogram(x,E,weights=w)[0].astype(float)
print(T.cls.unique())
for a in 'AC':
    g=d[(d.arm==a)]; P=pd.read_parquet(H+f'pairs_early_{a}.parquet'); P=P[P.ms>=8]; sl=g[~g.own&~g.pl]; o=g[g.own&~g.pl]; o1=o[~o.duplicated(['tag','event_id'],keep=False)]; N=hh(g[g.own].drop_duplicates(['tag','event_id']).ms); n2=hh(P.ms)
    # mixing: silent tracks at t>240 (truly unrelated) define the flat rate; unrelated tracks at all times are taken flat over the window that the late silent tracks show
    th=np.histogram(sl.t_arr_ns[sl.ms<14],np.arange(-240,721,60))[0]; print(a,'silent t_arr',th.tolist())
    t1=o1.t_arr_ns.sample(200000,random_state=1,replace=True).to_numpy(); hi=sl.t_arr_ns[sl.t_arr_ns>480]; nh=len(hi)/(len(hi)+2.5*sl.t_arr_ns.between(240,480).sum()); t2=np.where(rng.random(200000)<nh,rng.choice(hi.to_numpy(),200000),rng.uniform(-120,480,200000)); A=abs(t2-t1); gc,gs=(A<120).mean(),((A>240)&(A<480)).mean(); print('  gc %.3f gs %.3f'%(gc,gs))
    sr=sl[sl.t_arr_ns>240].assign(w=lambda x:np.where(x.t_arr_ns<480,2.5,1.)); ev=g[g.own].drop_duplicates(['tag','event_id']); r0=hh(sr.ms,sr.w)/hh(s.ms); key=lambda x:[x.nrun,x.cl,np.digitize(x.ms,E)-1]
    a1=ev.groupby(key(ev)).size(); b1=s.groupby(key(s)).size(); c1=sr.w.groupby(key(sr)).sum(); z=pd.concat([a1,b1,c1],axis=1,keys='abc').fillna(0); z=z[(z.a>0)&(z.b>0)]; lv=z.index.get_level_values(2); rr=(z.a*z.c/z.b).groupby(lv).sum()/z.a.groupby(lv).sum()
    D=abs(P['dt']); c,sb=hh(P.ms[D<120]),hh(P.ms[(D>240)&(D<480)]); U=KE[a]*r0; k=-1; R0=n2/N-U; ec=(c[k]/N[k]-U[k]*gc)/R0[k]; es=(sb[k]/N[k]-U[k]*gs)/R0[k]; q=gc/gs; print('  late: real pairs in centre %.3f side %.3f'%(ec,es)); R=(c-q*sb)/N/(ec-q*es); eR=np.sqrt(c+q*q*sb)/N/(ec-q*es); Ut=(n2/N-R)
    e0=np.hypot(n2**.5/N,U*.05)
    # capture share of tracked events: rate per proton, 12B + constant fitted to 34-74 ms
    t=T[(T.arm==a)&(T.cls=='both')] if 'both' in T.cls.unique() else None
    if t is None: z=T[T.arm==a]; t=z.groupby(['lo','hi'],as_index=False).agg(r1=('r1','mean'))
    TAU=29.14; xb=TAU*(np.exp(-t.lo/TAU)-np.exp(-t.hi/TAU))/(t.hi-t.lo); L=t.lo>=34; Am=np.c_[xb,np.ones(len(xb))]; co=np.linalg.lstsq(Am[L],t.r1[L],rcond=None)[0]; t=t.assign(cap=t.r1-Am@co)
    for i in range(len(E)-1):
        m=(t.lo>=E[i])&(t.hi<=E[i+1]); dt=(t.hi-t.lo)[m]; sh=(t.cap[m]*dt).sum()/(t.r1[m]*dt).sum() if m.any() else np.nan
        out.append(dict(arm=a,lo=E[i],hi=E[i+1],raw=100*n2[i]/N[i],unrel_silent=100*U[i],unrel_byrun=100*KE[a]*rr.get(i,np.nan),unrel_time=100*Ut[i],real_silent=100*R0[i],e_silent=100*e0[i],real_time=100*R[i],e_time=100*eR[i],cap_share=sh))
o=pd.DataFrame(out); 
for a in 'AC':
    m=o.arm==a; l=o[m&(o.lo>=25)]; f=lambda c:np.average(l[c],weights=[1,1]); 
    for c,e in (('real_silent','e_silent'),('real_time','e_time')): o.loc[m,'cap_'+c]=(o[c]-(1-o.cap_share)*f(c))[m]/o.cap_share[m]; o.loc[m,'e_cap_'+c]=o[e][m]/o.cap_share[m]
o.to_csv(H+'early2.csv',index=False); print(o.round(3).to_string())
for a in 'AC': print(a,'expected',X.loc[(a,8.,12.),['exp','eexp','ratio']].round(2).to_dict(),'share there',X.loc[(a,8.,12.),'share'])
