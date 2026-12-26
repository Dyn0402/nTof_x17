"""kern.py A|C RUN ND -- one-track events of one sub-run refitted with a narrower prompt sharing in y (nothing in the bundle changes; the kernel is changed in memory).
Same events, full pass-2 reconstruction for every kernel. -> kern_{arm}.csv (median chi2/dof of the y view, share of events with one good track, change of p0 and tan), kern_{arm}.parquet"""
import os,sys; Qd='/media/ucla/work/ntof_pass2/holistic2/csecond/'; arm,run,ND=sys.argv[1],sys.argv[2],int(sys.argv[3]); os.environ['CSBASE']=Qd+'runs/'; sys.path.insert(0,Qd)
from dgc2 import *; import bench2_tags as BT,time; from wft import model as wm
sub,tags=BT.TAGS[run]; ov=DG.Overlay(arm,run,sub,tags[0],n_max=1); st=ov.state(); init(BEAMB[arm],st,arm); from wft import reco as wr; HY=wr._CAL.hyper; H0=dict(HY); t0=time.time()
V=np.load(O+f'wf_{arm}_{run}.npz'); W=V['W']; e=V['e']; ft=V['ft']; ix=np.random.default_rng(12).permutation(len(e))[:ND]
K={'base':{},'sigma 0.25':dict(sigma_p0_y=.25),'sigma 0.20':dict(sigma_p0_y=.20),'sigma 0.15':dict(sigma_p0_y=.15),'core 0.3':dict(core_frac_y=.3),'rc_D x 1.5':dict(rc_D_y=H0['rc_D_y']*1.5),'sigma 0.20, rc_D x 1.5':dict(sigma_p0_y=.20,rc_D_y=H0['rc_D_y']*1.5)}
R=[]
for nm,k in K.items():
    HY.clear(); HY.update({**H0,**k}); wm.HYPER=dict(HY)
    for i in ix:
        r=DG.reco_event(1,{'x':W[i][0],'y':W[i][1]},dict(x=int(ft[i][0]),y=int(ft[i][1]))); g=good(r['cand']) if r else []; d=dict(kernel=nm,e=int(e[i]),n=len(g))
        if g: x,y=max(g,key=lambda t:t[0]['q_sum']+t[1]['q_sum']); d.update(cy=y['chi2']/y['dof'],cx=x['chi2']/x['dof'],qy=y['q_sum'],p0=y['p0'],ty=y['tan_theta'],tx=x['tan_theta'])
        R.append(d)
    print(arm,nm,'%.0f s'%(time.time()-t0),flush=True)
R=pd.DataFrame(R); R.to_parquet(O+f'kern_{arm}.parquet'); B=R[R.kernel=='base'].set_index('e'); out=[]; ok=set.intersection(*[set(g.e[g.n==1]) for _,g in R.groupby('kernel')])
for nm in K:
    g=R[R.kernel==nm].set_index('e'); q=g.loc[sorted(ok)]; b=B.loc[sorted(ok)]; r=q.cy/b.cy; hi=b.qy>b.qy.median(); out.append(dict(arm=arm,kernel=nm,n=len(q),one=(g.n==1).mean(),two=(g.n>1).mean(),chi2y=q.cy.median(),chi2y_high=q.cy[hi].median(),ratio=r.median(),ratio_err=1.25*r.std()/len(r)**.5,dtan=(q.ty-b.ty).median(),tan_rms=(q.ty-b.ty).std(),dp0=(q.p0-b.p0).median()))
X=pd.DataFrame(out); assert X.chi2y.nunique()>1,'the kernel change did not reach the fit'; X.to_csv(O+f'kern_{arm}.csv',index=False); print(X.round(3).to_string())
