"""pair_sim.py ARM NSINGLE NPAIR -- one electron, and two overlapping electrons (0-3 mm apart at the mesh, direction difference 0.05 rms), through the digitiser and the pass-2
reconstruction.  Electrons: 12B Geant4 steps, > 4.5 MeV at the gap.  Output pairs_<arm>.parquet with charge, depth profile, chi2, n_tracks."""
import os,sys
P='/media/ucla/work/ntof_pass2'; R='/home/dylan/PycharmProjects/nTof_x17'; HERE=os.path.dirname(os.path.abspath(__file__))
os.environ.update(X17_G4_W_MESH='35.1',X17_W_STRIP='35.1',WORK_DATA='/media/ucla/work',WFT_BEAM_BASE=P+'/overlay_runs/',G4DIGI_OUT=HERE,G4DIGI_REDUCED='/media/dylan/data/x17/ntof_cosmics/g4_angle/neutrons_ear2_he055e49')
sys.path[:0]=[R,HERE]; os.chdir(R)
import numpy as np,pandas as pd,pyarrow.parquet as pq,re
from ntof_cosmics.g4_digi import run_digi as RD,digitise as DG
arm,NS,NP=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); g4arm={'A':2,'C':3}[arm]; GAP={'A':27.7,'C':29.1}[arm]; ADC={'A':16.09}.get(arm)
_o=DG.reco_event
def hook(eid,W,ftst):
    from wft import reco as wr
    f=wr._worker_fit; box={}
    def ff(pl):
        r=f(pl); box['c']=r.get('_cand') or []; return r
    wr._worker_fit=ff
    try: r=_o(eid,W,ftst)
    finally: wr._worker_fit=f
    if r is not None:
        for c in box.get('c',[]):
            if c.get('track_id')==0: r[c['plane']+'_prof']=list(map(float,c.get('q_profile') if c.get('q_profile') is not None else []))
    return r
DG.reco_event=hook
def main():
    rng=np.random.default_rng(11); f=pq.ParquetFile(f'{P}/g4lib2/steps_b12/b12_job009.parquet'); ev=[]
    for g in range(f.num_row_groups):
        d=f.read_row_group(g).to_pandas(); d=d[(d.armID==g4arm)&(d.w>=35.1-GAP)&(d.w<=35.1)]
        a=d.groupby(['eventID','trackID']).agg(lo=('w','min'),hi=('w','max'),ke=('ke','max'),u0=('u','first'),u1=('u','last'),v0=('v','first'),v1=('v','last'),w0=('w','first'),w1=('w','last')).reset_index()
        a['tu']=(a.u1-a.u0)/(a.w1-a.w0); a['tv']=(a.v1-a.v0)/(a.w1-a.w0); a['u0']=a.u1; a['v0']=a.v1
        k=a[(a.lo<35.1-GAP+1)&(a.hi>34.1)&(a.ke>4.5)&(a.tu.abs()<.45)&(a.tv.abs()<.45)&(a.u0.abs()<150)&(a.v0.abs()<150)].drop_duplicates('eventID',keep=False).set_index('eventID')
        for e,x in d[d.eventID.isin(k.index)].groupby('eventID'): ev.append((x[['u','v','w','edep','time']],k.loc[e]))
        if len(ev)>NS+2*NP: break
    print('electrons',len(ev),flush=True); S=[]; T=[]
    for i in range(NS): x,k=ev[i]; S.append(x.assign(eventID=i)); T.append(dict(eventID=i,np=1,E1=x.edep.sum(),E2=0.,sep=0.,sx=0.,sy=0.,dtx=0.,dty=0.,tu=k.tu,tv=k.tv,ke1=k.ke))
    for j in range(NP):
        i=NS+j; x,k=ev[NS+2*j]; y,l=ev[NS+2*j+1]; r=rng.uniform(0,3); ph=rng.uniform(0,2*np.pi); du,dv=r*np.cos(ph),r*np.sin(ph); a,b=rng.normal(0,.05,2); y=y.copy(); z=y.w-35.1
        y['u']=y.u-(l.u0+l.tu*z)+(k.u0+du+(k.tu+a)*z); y['v']=y.v-(l.v0+l.tv*z)+(k.v0+dv+(k.tv+b)*z)
        S.append(pd.concat([x,y]).assign(eventID=i)); T.append(dict(eventID=i,np=2,E1=x.edep.sum(),E2=y.edep.sum(),sep=r,sx=du,sy=dv,dtx=a,dty=b,tu=k.tu,tv=k.tv,ke1=k.ke))
    S=pd.concat(S,ignore_index=True); S['trackID']=1; S['ke']=5.; S['armID']=g4arm; S['file']='p'; RD._read_steps=lambda *x,**k:S
    q,yx=(1710,1.041) if arm=='A' else (1789,1.014)
    a=RD.parser().parse_args(['g4','--steps','x','--g4-arm',str(g4arm),'--arm',arm,'--bundle',f'{P}/g4_sim/bundles/{arm}_sim','--recipe','pass2','--n','0','--seed','5','--t0-tracks',P+'/stage3_vt/tracks_run_145_stat090_0000.parquet','--q-x-median',str(q),'--yx',str(yx)])
    a.adc_per_e=ADC or float(re.search(r'events, adc/e ([\d.]+)',open(f'{P}/g4_sim/g4_{arm}_ear2_he055e49_pass2.log').read()).group(1)); a.select='none'; a.n=10**9
    jobs,b,sp,st=RD.setup(a); out=RD.run(jobs,b,st,a.min_strips,1,sp); out=out.drop(columns=[c for c in ('_splits','_cand','_ladder') if c in out]+['tan_u','tan_v']).merge(pd.DataFrame(T),on='eventID')
    out.to_parquet(f'{HERE}/pairs_{arm}.parquet'); print('done',len(out),flush=True)
main()
