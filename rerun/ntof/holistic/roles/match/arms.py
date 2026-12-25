"""flags3.py PART NPART | run sub -- re-timed scintillator content of every trigger.
For each detector tree and bunch the median time of the large hits is removed (the tree's stored flash time jitters bunch by bunch), then per arm:
 wmv = largest wall-group (top+bottom) sum [mV], pmv = largest plastic bar [mV], both within +-W of the trigger; tw, tp = their times [ns]; the same for the +100 us control (c_ columns).
-> flags3/<run>_<sub>.parquet, flags3/off_<run>_<sub>.parquet"""
from common import *; import pandas as pd,numpy as np,json,time
W=20.; F=json.load(open(REPO+'/mx_july_beam_qa/calib/adc_to_mv_run224524.json'))['factors']
FM=np.zeros((8,9))
for i,t in enumerate(['WALA','WALB','WALC','WALD','PSSA','PSSB','PSSC','PSSD']):
    for k,v in F[t].items():
        FM[i,int(k)]=v
def one(run,sub):
    e=pd.concat([pd.read_parquet(f).assign(ntof_run=int(f.split('_')[-2])) for f in glob.glob(f'{HERE}/slimev/{run}_{sub}_2*_events.parquet')],ignore_index=True)
    e=e[e.is_flash==0].sort_values('eventId').reset_index(drop=True)
    C2='/media/ucla/work/ntof_pass1/context_r2'; sl=f'/slim/ntof_hits_{run}_{sub}.parquet'; sl=C2+sl if os.path.exists(C2+sl) else OUTP+sl
    h=pd.read_parquet(sl,columns=['eventId','det','detn','dt_ns','amp','is_control','tof'],filters=[('det','<',8),('dt_ns','>',-120.),('dt_ns','<',120.)])
    ix=np.searchsorted(e.eventId.values,h.eventId.values); ok=(ix<len(e)); ix=np.minimum(ix,len(e)-1); ok&=e.eventId.values[ix]==h.eventId.values
    h=h[ok]; ix=ix[ok]; det=h.det.values.astype(int); dn=h.detn.values.astype(int); mv=h.amp.values*FM[det,dn]; dt=h.dt_ns.values.astype(float); ctl=h.is_control.values==1
    bk=pd.factorize(e.ntof_run.astype('int64')*100000+e.bunch)[0]; nb=bk.max()+1; hb=bk[ix]
    # stored flash time of every (bunch, tree, channel): tof - (t_pred + dt), from hits before 16 ms (float32 tof is good to 1 ns there)
    ch=det*8+dn-1; tp=e.t_pred_ns.values[ix]+ctl*1e5; ea=(tp<16.7e6); fl=h.tof.values.astype(float)-(tp+dt)
    TF=np.full((nb,64),np.nan); q=pd.DataFrame(dict(b=hb[ea],c=ch[ea],f=fl[ea])).groupby(['b','c']).f.median(); TF[q.index.get_level_values(0),q.index.get_level_values(1)]=q.values
    med=np.nanmedian(TF,axis=0); J=np.nan_to_num(TF-med)       # jitter of the stored flash time
    y=dt+J[hb,ch]
    big=(~ctl)&(mv>np.where(det<4,15,90))
    G=np.zeros(64)
    for c in np.unique(ch):
        v=y[big&(ch==c)]
        if len(v)<50: continue
        H,E=np.histogram(v,np.arange(-120,121,2)); m=E[H.argmax()]+1
        for _ in range(3): m=np.median(v[abs(v-m)<25])
        G[c]=m
    y=y-G[ch]; s=big&(abs(y)<40); q=pd.DataFrame(dict(b=hb[s],x=y[s])).groupby('b').x.median(); BO=np.zeros(nb); BO[q.index]=q.values   # one offset per bunch
    x=y-BO[hb]; out={'eventId':e.eventId.values,'ntof_run':e.ntof_run.values.astype('int32'),'bunch':e.bunch.values.astype('int32'),'t_ns':e.t_pred_ns.values,'matched':e.matched.values.astype('int8'),'arm':e['arm'].values.astype('int8'),'res':e.residual_ns.values.astype('f4')}
    n=len(e); arm=det%4; wall=det<4; grp=np.where(wall,(dn-1)//2,dn-1); sel=abs(x)<W
    for pre,cm in(('',~ctl),('c_',ctl)):
        for a in range(4):
            # wall: per group and end the largest hit
            m=cm&sel&wall&(arm==a); kk=ix[m]*8+(dn[m]-1); A=np.zeros(n*8); np.maximum.at(A,kk,mv[m]); T=np.zeros(n*8); o=np.argsort(mv[m]); T[kk[o]]=x[m][o]
            A=A.reshape(n,4,2);T=T.reshape(n,4,2); S=A.sum(2); j=S.argmax(1); r=np.arange(n); wm=S[r,j]
            out[f'{pre}wmv_{"ABCD"[a]}']=wm.astype('f4'); out[f'{pre}tw_{"ABCD"[a]}']=np.where(wm>0,(A[r,j]*T[r,j]).sum(1)/np.maximum(wm,1e-9),np.nan).astype('f4')
            if not pre:
                out[f'wg_{"ABCD"[a]}']=np.where(wm>0,j,-1).astype('int8'); out[f'wboth_{"ABCD"[a]}']=(A[r,j]>0).all(1)
            m=cm&sel&(~wall)&(arm==a); kk=ix[m]*2+(dn[m]-1); A=np.zeros(n*2); np.maximum.at(A,kk,mv[m]); T=np.zeros(n*2); o=np.argsort(mv[m]); T[kk[o]]=x[m][o]; A=A.reshape(n,2);T=T.reshape(n,2); j=A.argmax(1); pm=A[r,j]
            out[f'{pre}pmv_{"ABCD"[a]}']=pm.astype('f4'); out[f'{pre}tp_{"ABCD"[a]}']=np.where(pm>0,T[r,j],np.nan).astype('f4')
            if not pre: out[f'pb_{"ABCD"[a]}']=np.where(pm>0,j,-1).astype('int8')
    # second pass: physical frame, relative to the wall of the arm that triggered
    WE=[26,35,38,37];PE=[112,136,151,130]
    M=np.column_stack([(out[f'wmv_{a}']>.85*WE[i])&(out[f'pmv_{a}']>.85*PE[i])&(np.abs(out[f'tp_{a}']-out[f'tw_{a}'])<6) for i,a in enumerate('ABCD')])
    TW=np.column_stack([out[f'tw_{a}'] for a in 'ABCD']); ga=np.array([np.median(G[a*8:a*8+8]) for a in range(4)])
    ae=out['arm']; tr=np.where(M.any(1),np.where((ae>=0)&M[np.arange(n),np.maximum(ae,0)],ae,np.where(M,np.abs(TW),99).argmin(1)),-1)
    ref=np.where(tr>=0,ga[np.maximum(tr,0)]+TW[np.arange(n),np.maximum(tr,0)],np.nan)
    z=x+ga[arm]-ref[ix]; out={'eventId':e.eventId.values,'ntof_run':e.ntof_run.values.astype('int32'),'bunch':e.bunch.values.astype('int32'),'t_ns':e.t_pred_ns.values,'trg':tr.astype('int8')}
    sel=np.abs(z)<25; keep=np.zeros(n,bool)
    for pre,cm in(('',~ctl),('c_',ctl)):
        for a in range(4):
            for fam,N,m in(('w',8,cm&sel&wall&(arm==a)),('p',2,cm&sel&(~wall)&(arm==a))):
                kk=ix[m]*N+(dn[m]-1); A=np.zeros(n*N); np.maximum.at(A,kk,mv[m]); T=np.zeros(n*N); o=np.argsort(mv[m]); T[kk[o]]=z[m][o]; A=A.reshape(n,-1,2 if fam=='w' else 1); T=T.reshape(A.shape); S=A.sum(2); j=S.argmax(1); r=np.arange(n); q=S[r,j]
                L='ABCD'[a]; out[f'{pre}{fam}mv_{L}']=q.astype('f4'); out[f'{pre}t{fam}_{L}']=np.where(q>0,(A[r,j]*T[r,j]).sum(1)/np.maximum(q,1e-9),np.nan).astype('f4'); keep|=(q>(10 if fam=='w' else 20))&(tr!=a)
    d=pd.DataFrame(out); os.makedirs(HERE+'/arms',exist_ok=True); json.dump(dict(n=n,n_trig=int((tr>=0).sum()),ga=ga.tolist(),trg=np.bincount(tr[tr>=0],minlength=4).tolist()),open(f'{HERE}/arms/{run}_{sub}.json','w'))
    d[keep&(tr>=0)].to_parquet(f'{HERE}/arms/{run}_{sub}.parquet'); return int(keep.sum())
if __name__=='__main__':
    if sys.argv[1].startswith('run'): one(*sys.argv[1:3]); sys.exit()
    p,q=int(sys.argv[1]),int(sys.argv[2])
    for i,(r,s) in enumerate(subruns()):
        if i%q==p and not os.path.exists(f'{HERE}/arms/{r}_{s}.parquet') and os.path.exists(f'{OUTP}/slim/ntof_hits_{r}_{s}.parquet'):
            t=time.time(); print(r,s,one(r,s),round(time.time()-t,1),flush=True)
