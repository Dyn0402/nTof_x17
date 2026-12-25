"""spec.py -- energy of the blobs: q_blob / local single-track charge (25 mm cells x run) x median Geant4 deposit of a single 12B electron per unit path -> blobs.parquet, spec.csv, fig_blob_spectrum.png
blob: f >= 0.85 in both views (three neighbouring 60 ns bins hold 85 %), the other leg f < 0.8"""
import sys; sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic/pairs'); import lib; from lib import *; O='/media/ucla/work/ntof_pass2/holistic/close/'; D='/media/ucla/work/ntof_pass2/holistic/digi/'
import os
if not os.path.exists(O+'gain_map.parquet'):
    s=lib.load(['x_local','y_local','tanx','tany','q_total'],arms='AC',lo=25.,sel=False); s=s[s.gated&s.angle_calibrated&(s.ms<76)]; s=s[s.groupby(['ev','arm']).ms.transform('size')==1]; s['run']=s.run.astype(str); s['arm']=s.arm.astype(str); s['qn']=s.q_total/np.sqrt(1+s.tanx**2+s.tany**2); s['ix']=np.floor(s.x_local/25); s['iy']=np.floor(s.y_local/25)
    m0=s.groupby('arm').qn.median(); gr=s.groupby(['arm','run']).qn.median(); s['q2']=s.qn/pd.MultiIndex.from_frame(s[['arm','run']]).map(gr); gm=s.groupby(['arm','ix','iy']).q2.agg(['median','size']); gm=gm[gm['size']>=100]['median']; gm.to_frame('g').to_parquet(O+'gain_map.parquet'); gr.to_frame('g').to_parquet(O+'gain_run.parquet'); print(m0,gm.groupby('arm').describe(),gr.groupby('arm').describe())
gm=pd.read_parquet(O+'gain_map.parquet').g; gr=pd.read_parquet(O+'gain_run.parquet').g
def norm(arm,run,x,y): return pd.MultiIndex.from_arrays([arm,run]).map(gr).to_numpy(float)*pd.MultiIndex.from_arrays([arm,np.floor(x/25),np.floor(y/25)]).map(gm).to_numpy(float)
if __name__=='__main__':
    EM={}
    for a in 'AC':
        x=pd.read_parquet(D+f'steps_{a}.parquet',columns=['key','trackID','edep','u','v','w']); k=pd.read_parquet(D+f'sel_{a}.parquet').query("kind=='lone_p'").key.iloc[:6000]; x=x[x.key.isin(k)]; g=x.groupby('key'); e=g.edep.sum()/1e3; r=np.sqrt((g.u.max()-g.u.min())**2+(g.v.max()-g.v.min())**2+(g.w.max()-g.w.min())**2)/30; r=r.clip(1); gap={'A':27.7,'C':29.1}[a]; EM[a]=(e/r).median()*gap/30; print(a,'median deposit of a single electron over the gap %.2f keV'%EM[a],'edep unit check',x.edep.max())
    B=[]
    for nm in ('beam','cosmic'):
        p=pd.read_parquet(O+f'pairb_{nm}.parquet')
        for i,j in (('1','2'),('2','1')):
            q=p[(p['f'+i]>=.85)&(p['f'+j]<.8)]; B.append(pd.DataFrame(dict(sample=nm,arm=q.arm,run=q.run,tag=q.tag,event_id=q.event_id,ms=q.ms,q=q['q_total'+i],qo=q['q_total'+j],x=q['x_local'+i],y=q['y_local'+i],xo=q['x_local'+j],yo=q['y_local'+j],qx=q['x_q_sum'+i],qy=q['y_q_sum'+i],dtv=q['dtc'+i],tc=(q['x_tc'+i]+q['y_tc'+i])/2,dt=q['tb'+i]-q['tb'+j],s=q.s,txo=q['tanx'+j],tyo=q['tany'+j])))
    B=pd.concat(B,ignore_index=True); r=B.run.where(B['sample']=='beam'); n=norm(B.arm,B.run,B.x,B.y); med=B.arm.map(gr.groupby('arm').median())*pd.MultiIndex.from_arrays([B.arm,np.floor(B.x/25),np.floor(B.y/25)]).map(gm).to_numpy(float); B['n']=np.where(np.isfinite(n),n,med); B['E']=B.q/B.n*B.arm.map(EM); B.to_parquet(O+'blobs.parquet')
    ed=np.arange(0,16.1,.5)
    for nm in ('beam','cosmic'):
        for a in 'AC':
            q=B[(B['sample']==nm)&(B.arm==a)&(B.s<100)]; print(nm,a,len(q),'view time diff med/68',q.dtv.median().round(0),(q.dtv.quantile(.84)-q.dtv.quantile(.16)).round(0)/2); print(dict(zip(ed.round(1).tolist(),np.histogram(q.E,ed)[0].tolist())))
