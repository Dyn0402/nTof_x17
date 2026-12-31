"""rt.py I N [p]: refit of the second tracks with t0 held at the median of single trigger tracks (same chamber, view, sample phase; sigma 5 ns), both views; also a free refit from the same code (closure), and a one-over-two-track test -> rt[p]_I.parquet"""
import sys,pickle,glob,os; R='/home/dylan/PycharmProjects/nTof_x17'; sys.path.insert(0,R); import numpy as np,pandas as pd
import wft.model as wm,wft.reco as wr; from wft.calib import CalibrationBundle
sys.path.insert(0,R+'/rerun/ntof'); import ntof_recipe as NR
PP=len(sys.argv)>3; D='plp/' if PP else 'pl/'; E=pd.read_parquet('evp.parquet' if PP else 'ev.parquet'); J=pd.read_csv('jobsp.csv' if PP else 'jobs.csv').set_index(['run','tag','arm']).b
A=pd.read_parquet('ev2.parquet'); A=A[A.kind=='single']; M={p:A.groupby(['arm',p+'_ftst'])[p+'_t0'].agg(['median','size']) for p in 'xy'}
i,n=int(sys.argv[1]),int(sys.argv[2]); O=[]; cur=None
for f in sorted(glob.glob(D+'*.pkl'))[i::n]:
    b=os.path.basename(f)[:-4]; arm=b[-1]; e=E[((E.run+'_'+E.tag+'_'+E.arm)==b)&(E.kind!='single')]; bn=J[(e.run.iloc[0],e.tag.iloc[0],arm)]
    if cur!=bn: wr._worker_init('/media/ucla/work/ntof_pass1/bundles/pf/'+bn); NR.install(arm); cur=bn; cal=wr._CAL
    pay={p[0]:p for p in pickle.load(open(f,'rb'))['pay']}; c=pd.read_parquet(f[:-4]+'.candidates.parquet')
    for z in e.itertuples():
        if z.event_id not in pay: continue
        _,win,sd,nh,sp,ft=pay[z.event_id]; o=dict(ix=z.Index,nwx=len(win.get('x') or []),nwy=len(win.get('y') or []))
        for pl in 'xy':
            q=c[(c.event_id==z.event_id)&(c.plane==pl)]; p0=getattr(z,pl+'_p0'); W=win.get(pl) or []
            if not len(q) or not W: continue
            q=q.assign(d=(q.p0-p0).abs()).sort_values('d').iloc[0]; o[pl+'_d']=q.d; o[pl+'_w']=q.w; o[pl+'_t0']=q.t0; o[pl+'_split']=bool(q.split_child); k=(arm,ft[pl]); tp=float(M[pl]['median'].get(k,np.nan)); o[pl+'_tp']=tp
            if q.split_child: continue
            wm.set_nsamp(np.asarray(W[0]['W']).shape[1]); PR=wr.t0_prior_for(cal,pl,ft[pl]); fr=[wr.fit_plane(u,pl,cal,t0_prior=PR) for u in W]; fr=[(abs(x.p0-q.p0),x,u) for x,u in zip(fr,W) if x is not None]
            if not fr: continue
            _,x,u=min(fr,key=lambda v:v[0]); o.update({pl+'_wf':x.w,pl+'_pf':x.p0,pl+'_tf':x.t0,pl+'_cf':x.chi2,pl+'_dof':x.dof})
            if np.isfinite(tp):
                y=wr.fit_plane(u,pl,cal,t0_prior=(tp,5.)); 
                if y is not None: o.update({pl+'_wt':y.w,pl+'_pt':y.p0,pl+'_tt':y.t0,pl+'_ct':y.chi2})
            y=wr.fit_plane(u,pl,cal)
            if y is not None: o.update({pl+'_wn':y.w,pl+'_pn':y.p0,pl+'_tn':y.t0,pl+'_cn':y.chi2})
            o[pl+'_pred']=PR[0] if PR else np.nan
            try:
                pr=wr.two_track_probe(u,pl,x,cal.hyper); o[pl+'_rz']=pr['resid_z']; o[pl+'_ext']=pr['extent_mm']; o[pl+'_wid']=pr['width_mm']
            except Exception as ex: o[pl+'_rz']=np.nan
        O.append(o)
pd.DataFrame(O).to_parquet(f'rt{"p" if PP else ""}_{i}.parquet')
