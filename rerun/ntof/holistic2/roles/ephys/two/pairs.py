"""pairs.py -- every pair of good tracks in two chambers, one of which has the trigger (arm X), joined to every wall cluster of the other arm Y within +-1000 ns. -> cache/pairs_beam.parquet (pair x cluster; pairs without a cluster have dT null), cache/pairs_off.parquet (beam off, no walls)
Line of B from b_tanx, b_tany. Geometry as acscat (frozen): doca, vertex relative to the measured capsule axis (vax) and height (vy), opening angle of the outward tracks."""
import glob,os,numpy as np,pandas as pd; from pathlib import Path
CAP=np.array([-12.2,-35.,-5.7]); AX=np.array([-.082,1.,.097]); AX/=np.linalg.norm(AX); W=dict(A=(0,0,1.),B=(-1.,0,0),C=(0,0,-1.),D=(1.,0,0)); XH=dict(A=(1.,0,0),B=(0,0,1.),C=(-1.,0,0),D=(0,0,-1.))
WMIN=12.
def lines(P1,D1,P2,D2):
    w=P1-P2; b=(D1*D2).sum(1); d=(D1*w).sum(1); e=(D2*w).sum(1); den=np.maximum(1-b*b,1e-9); s=(b*e-d)/den; t=(e-b*d)/den; Q1=P1+s[:,None]*D1; Q2=P2+t[:,None]*D2; return np.linalg.norm(Q1-Q2,axis=1),(Q1+Q2)/2,b
def geo(j):
    f=lambda c,s:j[[f'{c}_{x}{s}' for x in 'xyz']].to_numpy(float); j['doca'],V,b=lines(f('p0','1'),f('d','1'),f('p0','2'),f('d','2')); j['open']=np.degrees(np.arccos(np.clip(b,-1,1))); v=V-CAP; j['vax']=np.linalg.norm(v-(v@AX)[:,None]*AX,axis=1); j['vy']=v[:,1]; return j
def orient(d):
    m=(d.arm=='B').to_numpy()
    if m.any():
        s=np.sign(np.polyfit(d.x_local[m],d.p0_z[m],1)[0]) if m.sum()>3 else 1.; D=np.c_[-np.ones(m.sum()),d.b_tany[m],s*d.b_tanx[m]]; d.loc[m,['d_x','d_y','d_z']]=D
    P,D=d[['p0_x','p0_y','p0_z']].to_numpy(float),d[['d_x','d_y','d_z']].to_numpy(float); D/=np.linalg.norm(D,axis=1)[:,None]; D*=np.sign(np.c_[P[:,0],P[:,2]][:,0]*D[:,0]+P[:,2]*D[:,2])[:,None]; d[['d_x','d_y','d_z']]=D; return d
T=['p0_x','p0_y','p0_z','d_x','d_y','d_z','t_arr_ns','t_arr_err_ns','q_rel','x_local','y_local','tanx','b_tanx','b_quality','x_t0','y_t0','track_id']
if __name__=='__main__':
    B,O=[],[]
    for f in sorted(glob.glob('cache/sel/*.parquet')):
        n=Path(f).stem; d=pd.read_parquet(f); 
        if len(d)==0: continue
        d=d[np.isfinite(d.d_z)|((d.arm=='B')&np.isfinite(d.b_tanx))]; d=orient(d.copy()); off=bool(d.cosmic.any()); key=['run','sub','event_id','tag']
        d['trg']=d.trig_arm.fillna(-1).astype(int).map({0:'A',1:'B',2:'C',3:'D'}).fillna('-')
        a=d[key+['ms','trg','arm','trig_A','trig_B','trig_C','trig_D']+T]; j=a.merge(a[['event_id','tag','arm']+T],on=['event_id','tag'],suffixes=('1','2'))
        j=j[j.arm1<j.arm2] if off else j[(j.arm1!=j.arm2)&(j.trg==j.arm1)]
        if len(j)==0: continue
        j=geo(j.reset_index(drop=True)); j['pid']=np.arange(len(j)); j['pair']=np.where(j.arm1<j.arm2,j.arm1+j.arm2,j.arm2+j.arm1)
        if off: O.append(j); continue
        j['trigY']=np.select([j.arm2==x for x in 'ABCD'],[j[f'trig_{x}'].fillna(False).astype(bool) for x in 'ABCD'],False)
        h=pd.read_parquet(f'cache/hits/{n}.parquet'); w=h[h.det<4].copy(); w['g']=(w.dn-1)//2; w=w.sort_values(['event_id','det','g','y']); new=(w.y.diff()>12)|(w.event_id.diff()!=0)|(w.det.diff()!=0)|(w.g.diff()!=0); w['c']=new.cumsum(); w['yw']=w.y*w.mv
        c=w.groupby('c').agg(event_id=('event_id','first'),det=('det','first'),g=('g','first'),mv=('mv','sum'),yw=('yw','sum')); c['y']=c.yw/c.mv; c=c[c.mv>WMIN].drop(columns='yw'); c['arm']=c.det.map(dict(enumerate('ABCD')))
        x=c[c.y.abs()<20].sort_values('mv',ascending=False).drop_duplicates(['event_id','arm']).rename(columns=dict(arm='arm1',mv='mv1',y='y1',g='g1'))[['event_id','arm1','mv1','y1','g1']]; j=j.merge(x,on=['event_id','arm1'],how='left')
        pl=h[(h.det>=4)].copy(); pl['arm2']=(pl.det-4).map(dict(enumerate('ABCD')))
        j=j.merge(c.rename(columns=dict(arm='arm2',mv='mv2',y='y2',g='g2'))[['event_id','arm2','mv2','y2','g2']],on=['event_id','arm2'],how='left'); j['dT']=j.y2-j.y1
        # largest plastic of arm Y within 10 ns of the cluster
        q=j[['event_id','arm2','y2']].reset_index().merge(pl[['event_id','arm2','mv','y']],on=['event_id','arm2']); q=q[(q.y-q.y2).abs()<10].groupby('index').mv.max(); j['pmv2']=q; j['pmv2']=j.pmv2.fillna(0.); B.append(j.drop(columns=['trig_A','trig_B','trig_C','trig_D']))
    B=pd.concat(B,ignore_index=True); B.to_parquet('cache/pairs_beam.parquet'); O=pd.concat(O,ignore_index=True); O.to_parquet('cache/pairs_off.parquet'); u=B.drop_duplicates(['run','sub','pid']); print(len(B),len(u),u.pair.value_counts().to_dict()); print('off',len(O),O.pair.value_counts().to_dict())
