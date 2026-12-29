"""own count of two-chamber pairs from stage3_r5 (own track selection, geometry, wall clusters). part npart"""
import sys,glob,os,numpy as np,pandas as pd,pyarrow.parquet as pq
from pathlib import Path
p,q=int(sys.argv[1]),int(sys.argv[2]); V='/media/ucla/work/ntof_pass2/stage3_r5/'; H='../pairs2/cache/hits/'
F=[f for f in sorted(glob.glob(V+'tracks_run_*.parquet')) if int(Path(f).stem.split('_')[2])>=84][p::q]
FL=['gated','point_like','corner_fake','low_charge','d_early','angle_calibrated']
C=['event_id','tag','arm','track_id','ntof_run','bunch','t_since_flash_ns','p0_x','p0_y','p0_z','d_x','d_y','d_z','x_local','b_tanx','b_tany','t_arr_ns','t_arr_err_ns','trig_arm']+FL
c0=np.array([-12.2,-35.,-5.7]); ax=np.array([-.082,1.,.097]); ax/=np.linalg.norm(ax); Z=dict(AC=14.22,BD=-12.42,AB=22.,AD=10.,BC=-8.5,CD=-6.)
O=[];S=[]
for f in F:
    n=Path(f).stem[7:]; have=set(pq.read_schema(f).names); d=pd.read_parquet(f,columns=[c for c in C if c in have])
    for c in C:
        if c not in d: d[c]=np.nan
    for c in FL: d[c]=d[c].astype('boolean').fillna(False).astype(bool)
    d['ms']=d.t_since_flash_ns/1e6; off=len(d)==0 or d.ms.notna().mean()<.001
    d=d[d.gated&(d.angle_calibrated|(d.arm=='B'))&(d.ms.between(8,76,inclusive='left')|off)]
    d['bad']=d.point_like|d.corner_fake|d.low_charge|d.d_early
    # B line
    m=(d.arm=='B').to_numpy()
    if m.sum()>3:
        s=np.sign(np.cov(d.x_local[m],d.p0_z[m])[0,1]); d.loc[m,'d_x']=-1.; d.loc[m,'d_y']=d.b_tany[m]; d.loc[m,'d_z']=s*d.b_tanx[m]
    d=d[np.isfinite(d[['p0_x','p0_y','p0_z','d_x','d_y','d_z']].to_numpy(float)).all(1)]
    d['trg']=d.trig_arm.map({0:'A',1:'B',2:'C',3:'D'})
    if not off:
        g=d[~d.bad]; u=g.drop_duplicates(['event_id','tag','arm']); u=u[u.trg==u.arm]; S.append(u.assign(s=np.digitize(u.ms,[12,26])).groupby(['arm','s']).size().rename('n').reset_index())
    P=d[['p0_x','p0_y','p0_z']].to_numpy(float); D=d[['d_x','d_y','d_z']].to_numpy(float); D/=np.linalg.norm(D,axis=1)[:,None]; D*=np.where(P[:,0]*D[:,0]+P[:,2]*D[:,2]>0,1,-1)[:,None]; d[['d_x','d_y','d_z']]=D
    k=['event_id','tag','arm','ms','trg','bad','track_id','p0_x','p0_y','p0_z','d_x','d_y','d_z','t_arr_ns','t_arr_err_ns']; a=d[k]
    j=a.merge(a.drop(columns=['ms','trg']),on=['event_id','tag'],suffixes=('1','2')); j=j[(j.arm1<j.arm2)] if off else j[(j.arm1!=j.arm2)&(j.trg==j.arm1)]
    if not len(j): continue
    G=lambda s,w:j[[f'{w}_{x}{s}' for x in 'xyz']].to_numpy(float); P1,P2,D1,D2=G('1','p0'),G('2','p0'),G('1','d'),G('2','d')
    N=np.cross(D1,D2); nn=np.linalg.norm(N,axis=1); r=P2-P1; j['doca']=np.abs((r*N).sum(1))/nn; t=(np.cross(r,D2)*N).sum(1)/nn**2; s=(np.cross(r,D1)*N).sum(1)/nn**2; M=(P1+t[:,None]*D1+P2+s[:,None]*D2)/2-c0
    j['open']=np.degrees(np.arctan2(nn,(D1*D2).sum(1))); j['vax']=np.linalg.norm(np.cross(M,ax),axis=1); j['vy']=M[:,1]; j['pair']=[''.join(sorted(x+y)) for x,y in zip(j.arm1,j.arm2)]; j['file']=n; j['off']=off; j=j.reset_index(drop=True)
    j['late']=np.nan; j['prompt']=False; j['nrand']=0; j['mv2']=np.nan
    j=j[(j.doca<20)&(j.vy.abs()<45)&(j.vax<60)].reset_index(drop=True)
    if not off and len(j):
        h=pd.read_parquet(H+n+'.parquet'); h=h[h.det<4]; h['g']=(h.dn-1)//2; E={k:v for k,v in h.groupby('event_id')}
        for i,x in j.iterrows():
            z=E.get(x.event_id)
            if z is None: continue
            cl={}
            for (dt,g),w in z.groupby(['det','g']):
                w=w.sort_values('y'); lab=(w.y.diff()>12).cumsum()
                for _,v in w.groupby(lab):
                    if v.mv.sum()>12: cl.setdefault('ABCD'[dt],[]).append(((v.y*v.mv).sum()/v.mv.sum(),v.mv.sum()))
            c1=[c for c in cl.get(x.arm1,[]) if abs(c[0])<20]
            if not c1: continue
            y1=max(c1,key=lambda c:c[1])[0]; z0=Z[x.pair]*(1 if x.arm1<x.arm2 else -1)
            for y2,mv in cl.get(x.arm2,[]):
                L=y2-y1+z0; er=np.hypot(x.t_arr_err_ns2 if x.t_arr_err_ns2==x.t_arr_err_ns2 else 60,20); ok=x.arm2=='B' or abs(x.t_arr_ns2-L)<2.5*er
                if abs(L)<8: j.loc[i,'late']=L; j.loc[i,'mv2']=mv; j.loc[i,'near']=True
                if ok and abs(L)<8: j.loc[i,'prompt']=True
                if ok and 150<=L<=600: j.loc[i,'nrand']+=1
    O.append(j)
pd.concat(O,ignore_index=True).to_parquet(f'obs_{p}.parquet'); pd.concat(S).groupby(['arm','s']).n.sum().reset_index().to_csv(f'den_{p}.csv',index=False)
