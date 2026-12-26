"""resid.py A|C RUN SUB TAG -- fit residuals (data - model, ADC, gain-corrected) of real one-track events (>= 20 ms, gated) from the waveforms, with the stage-2 fit parameters and charge profile (no refit).
Strips are aligned on the fitted track; samples on t0. -> res_{arm}_{tag}.npz (per event and view: D data and R residual on [-8..8] strips x 20 samples, fractional offsets), res_{arm}_{tag}.parquet (parameters, chi2 recomputed)"""
import os,sys; arm,run,sub,tag=sys.argv[1:5]; os.environ['CSBASE']='/media/ucla/work/ntof_pass2/overlay_runs/' if run=='run_145' else '/media/ucla/work/ntof_pass2/holistic2/csecond/runs/'; sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic2/csecond')
from dgc2 import *; from wft import model as wm,reco as wr,io as wio
wr._worker_init(BEAMB[arm]); install(arm); ov=DG.Overlay(arm,run,sub,tag,n_max=1); wm.set_nsamp(ov.n_sample); st=ov.state()
t=pd.read_parquet(P+f'/stage3_vt/tracks_{run}_{sub}.parquet',columns=['arm','tag','event_id','gated','t_since_flash_ns','track_id','x_local','y_local']); t=t[(t.arm==arm)&(t.tag==tag)&t.gated.fillna(False).astype(bool)]; t=t[(t.groupby('event_id').event_id.transform('size')==1)&(t.t_since_flash_ns>20e6)]
c=pd.read_parquet(P+f'/stage2/{run}/{sub}/{arm}/{run}_{sub}_{tag}_{arm}.candidates.parquet'); c=c[c.track_id>=0].merge(t[['event_id','track_id','x_local','y_local']],on=['event_id','track_id']); R=[];D_=[];M_=[]
for p in 'xy':
    q=c[c.plane==p].drop_duplicates('event_id').set_index('event_id'); pm=st['pos_maps'][p]; nz=st['noise'][p]
    for e,f,W in ov.rdr[p].iter_events(set(q.index.astype(int))):
        r=q.loc[int(e)]; hw=6*.78+abs(r.w)*1080; lo,hi=sorted((r.p0,r.p0+r.w*840)); k=np.where((pm>lo-9*.78)&(pm<hi+9*.78))[0]; k=k[np.argsort(pm[k])]; Pp=dict(W=W[k],pos=pm[k],noise=nz[k],ch=k); w,n,pos,sat=wm.prep_plane(Pp,p); mod=wm.model_waveforms(p,pos,r.p0,r.w,r.t0,np.asarray(r.q_profile,float),wm.HYPER); res=w-mod; dead=n>1e8; res[dead]=np.nan; w=w.copy(); w[dead]=np.nan
        ck=np.nansum((res/n[:,None])**2); i0=int(np.argmin(abs(pos-r.p0))); o=np.full((17,wm.NSAMP),np.nan); d=o.copy()
        for j in range(-8,9):
            if 0<=i0+j<len(pos): o[j+8]=res[i0+j]; d[j+8]=w[i0+j]
        D_.append(d); M_.append(o); R.append(dict(plane=p,event_id=int(e),p0=r.p0,w=r.w,tan=r.tan_theta,t0=r.t0,q=r.q_sum,chi2=r.chi2,dof=r.dof,ck=ck,nr=len(k)*wm.NSAMP,off=pos[i0]-r.p0,sat=int(r.n_sat_strips),peak=np.nanmax(w),noise=np.median(n[~dead]),resc=r.rescued,ch=k[i0],x=r.x_local,y=r.y_local,rms=np.nanstd(res)))
R=pd.DataFrame(R); R.to_parquet(O+f'res_{arm}_{tag}.parquet'); np.savez_compressed(O+f'res_{arm}_{tag}.npz',D=np.array(D_,np.float32),R=np.array(M_,np.float32)); print(arm,tag,R.groupby('plane').size().to_dict(),'chi2 recomputed / stored, median',{p:round((g.ck/g.chi2).median(),2) for p,g in R.groupby('plane')},'chi2/dof',{p:round((g.chi2/g.dof).median(),2) for p,g in R.groupby('plane')})
