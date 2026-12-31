"""rf.py I N: refits on the stored windows. free = production result; ch = slope held at the capsule line; also a mirror test: slope held at the point reflected about the free slope (same distance, no meaning) -> rf_I.parquet"""
import sys,pickle,glob,os; R='/home/dylan/PycharmProjects/nTof_x17'; sys.path.insert(0,R); import numpy as np,pandas as pd; from scipy.optimize import minimize
import wft.model as wm,wft.reco as wr; from wft import diag; from wft.calib import CalibrationBundle
sys.path.insert(0,R+'/rerun/ntof'); import ntof_recipe as NR
E=pd.read_parquet('ev.parquet'); J=pd.read_csv('jobs.csv').set_index(['run','tag','arm']).b; T=pd.read_parquet('tmap.parquet')
i,n=int(sys.argv[1]),int(sys.argv[2]); O=[]; cur=None
for f in sorted(glob.glob('pl/*.pkl'))[i::n]:
    b=os.path.basename(f)[:-4]; arm=b[-1]; e=E[(E.run+'_'+E.tag+'_'+E.arm)==b]; bn=J[(e.run.iloc[0],e.tag.iloc[0],arm)]
    if cur!=bn: wr._worker_init('/media/ucla/work/ntof_pass1/bundles/pf/'+bn); NR.install(arm); cur=bn; cal=wr._CAL
    pay={p[0]:p for p in pickle.load(open(f,'rb'))['pay']}; c=pd.read_parquet(f[:-4]+'.candidates.parquet')
    for z in e.itertuples():
        if z.event_id not in pay: O.append(dict(ix=z.Index,err='no window')); continue
        _,win,sd,nh,sp,ft=pay[z.event_id]; o=dict(ix=z.Index,err='',nh=nh,ftx=ft['x'],fty=ft['y'])
        for pl,gm,gc in (('x',z.tl,z.cl),('y',z.th,z.ch)):
            q=c[(c.event_id==z.event_id)&(c.plane==pl)]; p0=getattr(z,pl+'_p0'); 
            if not len(q): o['err']+=pl+' none '; continue
            q=q.assign(d=(q.p0-p0).abs()).sort_values('d').iloc[0]; o.update({pl+'_dp0':q.d,pl+'_split':q.split_child,pl+'_resc':q.rescued,pl+'_nc':q.n_candidates})
            W=win.get(pl) or []; P=[u for u in W if u['pos'].min()-6<=q.p0+0*q.w and q.p0<=u['pos'].max()+12]
            # window whose production fit this is: smallest chi2 difference
            if q.split_child or not W: continue
            h=cal.hyper; best=None
            for u in W:
                w_,nz,pos,sat=wm.prep_plane(u,pl)
                if w_.shape[1]!=wm.NSAMP: wm.set_nsamp(w_.shape[1]); w_,nz,pos,sat=wm.prep_plane(u,pl)
                x2=wm.chi2_plane(pl,w_,nz,pos,sat,q.p0,q.w,q.t0,h,snap_t0=False)[0]; dq=abs(x2-q.chi2)
                if best is None or dq<best[0]: best=(dq,u,w_,nz,pos,sat,x2)
            dq,u,w_,nz,pos,sat,x2=best; o.update({pl+'_chi':x2,pl+'_dchi':dq,pl+'_dof':int((~sat).sum()),pl+'_t0':q.t0,pl+'_w':q.w,pl+'_u50':q.q_u50,pl+'_ue':q.q_uend,pl+'_ns':len(pos)})
            a=T.loc[(arm,pl),'a']; C=lambda v:wm.chi2_plane(pl,w_,nz,pos,sat,v[0],W0,v[1],h,snap_t0=False)[0]; tc=q.q_u50
            for nm,gs in (('ch',gc),('mi',2*gm-gc),('ze',gm+.1),('zf',gm-.1)):
                W0=q.w+(gs-gm)/a; r=min((minimize(C,[q.p0-(W0-q.w)*tc,q.t0+dt],method='Nelder-Mead',options=dict(initial_simplex=[[q.p0-(W0-q.w)*tc,q.t0+dt],[q.p0-(W0-q.w)*tc+1,q.t0+dt],[q.p0-(W0-q.w)*tc,q.t0+dt+20]],xatol=.05,fatol=.5,maxiter=80)) for dt in (-40,40)),key=lambda r:r.fun); o.update({pl+'_chi_'+nm:r.fun,pl+'_t0_'+nm:r.x[1],pl+'_p0_'+nm:r.x[0]})
        O.append(o)
pd.DataFrame(O).to_parquet(f'rf_{i}.parquet')
