"""figjudge.py -- judge_final.csv, fig_judge.png, fig_injection.png, fig_xonly.png.  Same cuts for both chains (gated, charge per strip > 0.25 of the late median).
'+cut' adds |ln(qx/qy)+0.07| < 1.2 and <= 60 strips per view, applied before 30 ms only (chosen on even acquisitions, clean2.py)."""
import numpy as np,pandas as pd,matplotlib.pyplot as plt
T=pd.read_parquet('ev_tracks.parquet').reset_index(drop=True); T=T[T.ampn>=.25]; T['odd']=T.tag.str[-3:].astype(int)%2==1; T['pt']=T.wall&(T.dca<40)
T['cut']=(T.ms>30)|(((np.log(T.x_q_sum/T.y_q_sum)+.07).abs()<1.2)&(T[['x_n_strips','y_n_strips']].max(axis=1)<=60)); tags=list(T.tag.unique())
A=pd.read_parquet('/media/ucla/work/ntof_pass2/holistic/tracks/cache/trk_A.parquet',columns=['tag','ms','gated','dca_source_mm','wall_A'],filters=[('gated','==',True),('tag','in',tags)]); A=A[A.wall_A&(A.dca_source_mm<40)]; A['odd']=A.tag.str[-3:].astype(int)%2==1
def rep(d):
    d=d.sort_values(['tag','event_id']); x,y,t,e,g=(d[c].to_numpy() for c in ('x_local','y_local','ms','event_id','tag')); n=k=0
    for s in range(1,8):
        m=(g[s:]==g[:-s])&(e[s:]!=e[:-s])&(abs(t[s:]-t[:-s])<.3)&(abs(e[s:]-e[:-s])<4); n+=m.sum(); k+=(m&(abs(x[s:]-x[:-s])<4)&(abs(y[s:]-y[:-s])<4)).sum()
    return k,n
E=[5,8,12,16,18,20,22,24,26,30,40,76]; C={'pass 2':(T['mode']=='pass2'),'live_cm':(T['mode']=='live'),'live_cm + cut':(T['mode']=='live')&T.cut}; r=[]
for half,h in (('all',None),('odd',True)):
    for n,m in C.items():
        for lo,hi in zip(E[:-1],E[1:]):
            q=T[m&(T.ms>=lo)&(T.ms<hi)&((T.odd==h) if h else True)]; a=((A.ms>=lo)&(A.ms<hi)&((A.odd==h) if h else True)).sum(); p=q.pt.sum(); f=1-q.wall.mean(); k,nr=rep(q)
            r.append(dict(half=half,chain=n,lo=lo,hi=hi,tracks=len(q),no_wall=f,no_wall_err=np.sqrt((f*(1-f)+.2/len(q))/len(q)),pointing=p,DA=p/a,DA_err=p/a*np.sqrt(1/max(p,1)+1/a),repeat=k/max(nr,1),n_neigh=nr))
R=pd.DataFrame(r); R.to_csv('judge_final.csv',index=False); print(R[R.half=='odd'].round(3).to_string()); O=R[R.half=='all']
f,a=plt.subplots(2,2,figsize=(12,8)); a=a.ravel()
for (n,c) in zip(C,('C3','C0','k')):
    s=O[O.chain==n]; x=np.sqrt(s.lo*s.hi); k=dict(color=c,marker='o',lw=1,capsize=2,label=n); a[0].errorbar(x,s.no_wall,s.no_wall_err,**k); a[1].errorbar(x,s.pointing/(s.hi-s.lo),np.sqrt(s.pointing)/(s.hi-s.lo),**k); a[2].errorbar(x,s.DA,s.DA_err,**k); a[3].errorbar(x,s['repeat'],np.sqrt((s['repeat']*(1-s['repeat'])+.2/s.n_neigh.clip(lower=1))/s.n_neigh.clip(lower=1)),**k)
for x,t in zip(a,('D tracks without a wall signal / all','wall signal and < 40 mm from the axis [per ms]','D / A, tracks with wall and pointing','pairs of neighbouring triggers at one place')): x.set_xscale('log'); x.set_xticks([6,10,15,20,30,50],[6,10,15,20,30,50]); x.minorticks_off(); x.set(xlabel='time since flash [ms]',ylabel=t); x.legend()
f.tight_layout(); f.savefig('fig_judge.png',dpi=100)
b=pd.read_parquet('inj/result.parquet'); b['bin']=pd.cut(b.ms,[12,16,20,22,24,30,80]); f,x=plt.subplots(figsize=(7,4.7)); b=b[b['mode']=='live']; g=b.groupby('bin',observed=True)
for v,l,c in (('good','found in both views, both angles within 0.05','C0'),('x','found in the x view','C1')): p=g[v].mean(); x.errorbar(g.ms.mean(),p,np.sqrt((p*(1-p)+.01)/g.size()),color=c,marker='o',capsize=2,label=l)
w=b.assign(w=(b.fx>.9)&(b.fy>.9)).groupby('bin',observed=True).w.mean(); x.plot(g.ms.mean(),w,'k--',label='> 90 % of the charge on working channels'); x.set(xlabel='time since flash [ms]',ylabel='share of the injected tracks (live_cm)',ylim=(0,1.05)); x.legend(); f.tight_layout(); f.savefig('fig_injection.png',dpi=100)
X=pd.read_csv('xonly.csv'); f,x=plt.subplots(figsize=(7,4.7))
for m,c,l in (('pass2','C3','pass 2'),('live','C0','live_cm')): s=X[X['mode']==m]; t=np.sqrt(s.lo*s.hi); x.errorbar(t,s.net,s.enet,color=c,marker='o',capsize=2,label=l+', background subtracted'); x.plot(t,s.fbg,color=c,ls=':',label=l+', background')
x.set_xscale('log'); x.set_xticks([4,6,10,15,20,30,50],[4,6,10,15,20,30,50]); x.minorticks_off(); x.set(xlabel='time since flash [ms]',ylabel='D triggers with an x track on the capsule line'); x.legend(); f.tight_layout(); f.savefig('fig_xonly.png',dpi=100)
