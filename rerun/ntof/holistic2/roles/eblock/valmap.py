"""valmap.py [data] -- does acceptance() predict where early tracks are missing?
Own-wall tracks pointing to the capsule (< 40 mm), same time slice: tracks after dedicated pulses against tracks after parasitic pulses x A(dedicated)/A(parasitic) x protons and live time.
No free normalisation.  Odd runs shown, even runs in the csv. -> valmap.csv, valratio.csv, fig_validation.png"""
import pandas as pd,numpy as np,matplotlib.pyplot as plt
from accept import Acceptance
from sept26_prelim_analysis.pass1_tracks import denominators
A=Acceptance(); d=pd.read_parquet('val.parquet'); runs=sorted(d.run.unique()); d['cls']=np.where(d.intensity_e10>=600,'ded','par'); B=np.r_[2,3,4,5,6,7,8,9,10,12,14.]; O=[];M=[]
q=d[d.cls=='par']; pd_,_=A(q.arm.to_numpy(),q.ms,np.full(len(q),840.),q.run,q.x_local,q.y_local,q.tanx,q.tany,error=False); d.loc[q.index,'w']=np.where(q.p>.15,pd_/np.maximum(q.p,.15),0); d.loc[q.index,'use']=q.p>.15; d.loc[d.cls=='ded','use']=True
for odd in (1,0):
    rr=[r for r in runs if r%2==odd]
    for arm in 'AC':
        N={c:denominators(B,arm=arm,runs=[f'run_{r}' for r in rr],intensity_class=c).reset_index(drop=True) for c in ('ded','par')}
        for i,(lo,hi) in enumerate(zip(B[:-1],B[1:])):
            s=d[(d.arm==arm)&(d.run%2==odd)&(d.ms>=lo)&(d.ms<hi)]; k=(N['ded'].protons[i]*N['ded'].w_live[i])/(N['par'].protons[i]*N['par'].w_live[i]); a,b=s[s.cls=='ded'],s[(s.cls=='par')&(s.use==True)]
            nb=len(b)*k; O.append(dict(odd=odd,arm=arm,lo=lo,hi=hi,n_ded=len(a),n_par=len(b),ratio=len(a)/nb,ratio_err=len(a)/nb*np.sqrt(1/max(len(a),1)+1/len(b)),pred=b.w.mean(),pred_err=0.))
            for v in ('x_local','y_local'):
                e=np.linspace(-200,200,17); ha=np.histogram(a[v],e)[0]; hb=np.histogram(b[v],e)[0]*k; hw=np.histogram(b[v],e,weights=b.w)[0]*k; w2=np.histogram(b[v],e,weights=b.w**2)[0]*k*k
                M.append(pd.DataFrame(dict(odd=odd,arm=arm,lo=lo,view=v[0],pos=(e[1:]+e[:-1])/2,obs=ha,flat=hb,pred=hw,pred_err=np.sqrt(w2))))
O=pd.DataFrame(O); O['obs_over_pred']=O.ratio/O.pred; O['err']=O.obs_over_pred*O.ratio_err/O.ratio; O.to_csv('valratio.csv',index=False); print(O.round(3).to_string()); M=pd.concat(M); M.to_csv('valmap.csv',index=False)
for odd in (1,0):
  for arm in 'AC':
    for lo in B[:-1]:
        for v in 'xy':
            s=M[(M.odd==odd)&(M.arm==arm)&(M.lo==lo)&(M['view']==v)&(M.flat>8)]; f=s.obs.sum()/max(s.pred.sum(),1e-9); f0=s.obs.sum()/max(s.flat.sum(),1e-9); 
            if s.obs.sum()<150: continue
            c1=((s.obs-f*s.pred)**2/(s.obs.clip(1)+(f*s.pred_err)**2)).sum(); c0=((s.obs-f0*s.flat)**2/(s.obs.clip(1)+f0**2*s.flat*(s.flat.sum()/max((M[(M.odd==odd)&(M.arm==arm)&(M.lo==lo)&(M['view']==v)].flat.sum()),1)))).sum(); print('odd' if odd else 'even',arm,lo,v,'shape chi2 with acceptance %.0f, without %.0f, bins %d, correlation %.2f'%(c1,c0,len(s),np.corrcoef(s.obs/s.flat,s.pred/s.flat)[0,1]))
f,ax=plt.subplots(2,4,figsize=(17,7.5))
for i,arm in enumerate('AC'):
    for j,(v,lo) in enumerate((('x',4.),('y',4.),('x',6.),('y',6.))):
        lo=lo+(arm=='A')*1.0 if j<2 else lo+(arm=='A'); s=M[(M.odd==1)&(M.arm==arm)&(M.lo==lo)&(M['view']==v)]; x=ax[i,j]; x.step(s.pos,s.flat,where='mid',color='.6',label='parasitic tracks, scaled (no blocking)'); x.fill_between(s.pos,s.pred-s.pred_err,s.pred+s.pred_err,step='mid',color='#2a6fb5',alpha=.35); x.step(s.pos,s.pred,where='mid',color='#2a6fb5',label='x acceptance()'); x.errorbar(s.pos,s.obs,np.sqrt(s.obs.clip(1)),fmt='o',ms=4,color='#b5402a',label='dedicated tracks'); x.set_title(f'{arm}, {lo:.0f}-{lo+1:.0f} ms',fontsize=10); x.set_xlabel(f'track position {v} [mm]'); x.grid(alpha=.3)
    ax[i,0].set_ylabel('tracks per 25 mm')
ax[0,0].legend(fontsize=8); f.tight_layout(); f.savefig('fig_validation.png',dpi=100)
