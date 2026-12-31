"""final.py -- totals per target and chamber with the right beam and capsule, ratio to the measured charge, pattern over the chambers -> final.json, pattern.csv, fig2_ratio_pattern.png"""
import glob,json,os,numpy as np,pandas as pd,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from red9 import part,W
def many(p):                                        # runs of the same records: mean; the covariance of the mean = between-event part / n (records' own spread is small against it)
    o=[]
    for f in sorted(glob.glob(W+p+'*_t0.root')):
        try: o.append(part(os.path.basename(f)[:-8]))
        except Exception: pass
    print(p,len(o),[round(x[0].mean(),2) for x in o]); s=np.mean([x[0] for x in o],0); C=sum(x[1] for x in o)/len(o)**2; return s,C
def add(*l): return sum(x[0] for x in l),sum(x[1] for x in l)
def wm(a,b): wa,wb=1/np.trace(a[1]),1/np.trace(b[1]); f=wa/(wa+wb); return f*a[0]+(1-f)*b[0],f*f*a[1]+(1-f)**2*b[1]
FI=many('none_new_F'); FH=many('he_new_F'); F=((2*FI[0]+FH[0])/3,(4*FI[1]+FH[1]*1.)/9+4/9*0*FI[1])       # weights = uses per record (50, 25); same records, so the error is an upper value of the sampling part
F=(F[0],np.maximum(FI[1],0))                        # conservative: error of the larger run, records are shared
B={t:add(many(t+'_new_B1'),many(t+'_new_N.'),many(t+'_new_G.')) for t in('none','b4c','he')}; S=many('he_new_S')
T=dict(none=add(B['none'],F),b4c=add(B['b4c'],F),he=add(B['he'],S,F)); e4=lambda C:float(np.sqrt(C.sum())/4)
MS=dict(none=(18.40,11.2,32.2),b4c=(22.95,17.0,41.3),he=(28.33,21.3,50.1)); O={}
shift=np.array([many(k)[0].mean() for k in('he_near_B1','he_far_B1','he_new_B1')]); vessel=many('he_newV_B1')[0].mean()/shift[2]-1
for t in T:
    s,C=T[t]; m=s.mean(); d,lo,hi=MS[t]; O[t]=dict(sim=m,stat=e4(C),ABCD=s.tolist(),eABCD=np.sqrt(np.diag(C)).tolist(),beam=B[t][0].mean()+(S[0].mean() if t=='he' else 0),field=F[0].mean(),meas=[d,lo,hi],ratio=[m/d,m/hi,m/lo])
    print(t,'sim %.2f+-%.2f'%(m,e4(C)),'A B C D',np.round(s,1),'+-',np.round(np.sqrt(np.diag(C)),1),'ratio %.2f (%.2f-%.2f)'%tuple(O[t]['ratio']))
Na=B['none']; ad={t:(B[t][0]-Na[0]+(S[0] if t=='he' else 0),B[t][1]+Na[1]+(S[1] if t=='he' else 0)) for t in('b4c','he')}
for t in ad: s,C=ad[t]; O['added '+t]=dict(sim=s.mean(),stat=e4(C),ABCD=s.tolist(),eABCD=np.sqrt(np.diag(C)).tolist()); print('added',t,'%.2f+-%.2f'%(s.mean(),e4(C)),np.round(s,1),np.round(np.sqrt(np.diag(C)),1))
sysm=(shift[0]-shift[1])/2; O['syst']=dict(beam_place_2p6mm=float(sysm),vessel=float(vessel),rel_B1=float(sysm/shift[2])); print('place +-2.6 mm: +-%.2f e6 on %.2f (n > 5 MeV), drawn vessel %+.0f %%'%(sysm,shift[2],100*vessel))
# pattern
CC=pd.read_csv('/home/dylan/PycharmProjects/nTof_x17/ntof_gamma_flash/charge_configs/results/comparison_ratios_per_chamber.csv'); P=[]
def meas(c,cfg): q=CC[(CC.comparison==c)&(CC.cfg.str.startswith(cfg))&(CC.per=='p')].set_index('det').loc[list('ABCD')]; return q.ln_ratio.astype(float).values,q.ln_err.astype(float).values
rng=np.random.default_rng(1); smp=lambda x,n=4000:rng.multivariate_normal(x[0],x[1],n)
f,b,h,s_,n=[smp(x) for x in(F,B['b4c'],B['he'],S,B['none'])]
fig,A=plt.subplots(1,2,figsize=(10,4)); X=np.arange(4)
for ax,(c,cfg,num,den,nm) in zip(A,(('a_target_vs_none_95_5','3He',h+s_+f,n+f,'³He capsule / no target'),('c_b4c_vs_3he','B4C',b+f,h+s_+f,'B₄C disc / ³He capsule'))):
    y,e=meas(c,cfg); r=np.log(np.clip(num/np.clip(den,.1,None),.05,None)); m,sg=np.median(r,0),r.std(0); Cv=np.cov(r.T); D=y-m; H=np.eye(4)[:3]-np.eye(4)[3]; V=np.diag(e**2)+Cv; chi=lambda d: float((H@d)@np.linalg.solve(H@V@H.T,H@d)); flat=float((H@y)@np.linalg.solve(H@np.diag(e**2)@H.T,H@y))
    O['pattern '+cfg]=dict(meas=np.exp(y).tolist(),meas_lnerr=e.tolist(),sim=np.exp(m).tolist(),sim_lnerr=sg.tolist(),chi2_shape_sim=chi(D),chi2_flat=flat,dof=3); print(nm,'meas',np.exp(y).round(2),'sim',np.exp(m).round(2),'+-',sg.round(2),'shape chi2/3: simulation %.1f, flat %.1f'%(chi(D),flat))
    ax.errorbar(X-.08,np.exp(y),yerr=[np.exp(y)-np.exp(y-e),np.exp(y+e)-np.exp(y)],fmt='ko',label='measured'); ax.errorbar(X+.08,np.exp(m),yerr=np.exp(m)*sg,fmt='s',mfc='w',c='#c8641e',label='simulated, right beam and capsule'); ax.set_xticks(X,list('ABCD')); ax.set_xlabel('chamber'); ax.set_ylabel('ratio of the flash charge'); ax.set_title(nm,fontsize=10); ax.axhline(1,c='.7',lw=.8); ax.set_ylim(0,None); ax.legend(fontsize=8)
    P+=[dict(comparison=nm,det=k,meas=np.exp(y[i]),meas_lnerr=e[i],sim=np.exp(m[i]),sim_lnerr=sg[i]) for i,k in enumerate('ABCD')]
fig.tight_layout(); fig.savefig('fig2_pattern.png',dpi=140); pd.DataFrame(P).to_csv('pattern.csv',index=False); json.dump(O,open('final.json','w'),indent=1)
