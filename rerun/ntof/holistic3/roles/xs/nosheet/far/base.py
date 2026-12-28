"""base.py -- single gated late (>= 25 ms) tracks of A, C, D with re-timed scintillators, 3-D line, miss distance to the measured capsule axis (pose x -12.2, y -35, z -5.7, lean -0.082, +0.097) -> cache/base_{A,C,D}.parquet; beam-off the same without scintillators -> cache/off_trk_{a}.parquet"""
import numpy as np,pandas as pd,csv,sys
X0,Y0,Z0,LX,LZ=-12.2,-35.,-5.7,-.082,.097
def miss(d,a):
    """s: signed horizontal miss at the height where the line crosses the axis plane; yc: that height; doca: 3-D distance between line and (infinite) axis; ya: height on the axis at closest approach"""
    p=d[['p0_x','p0_y','p0_z']].to_numpy(float); v=d[['d_x','d_y','d_z']].to_numpy(float); v/=np.linalg.norm(v,axis=1)[:,None]
    u=np.array([LX,1.,LZ]); u/=np.linalg.norm(u); q=np.array([X0,Y0,Z0]); n=np.cross(v,u); nn=np.linalg.norm(n,axis=1); d['doca']=((q-p)*n).sum(1)/nn
    w=p-q; b=v@u; D,E=(v*w).sum(1),w@u; den=1-b*b; d['ya']=q[1]+((E-b*D)/den)*u[1]
    i,j=(2,0) if a in 'AC' else (0,2); li,lj=(LZ,LX) if a in 'AC' else (LX,LZ); t=np.zeros(len(d))
    for _ in range(3): y=p[:,1]+t*v[:,1]; t=(q[i]+li*(y-Y0)-p[:,i])/v[:,i]
    y=p[:,1]+t*v[:,1]; d['s']=p[:,j]+t*v[:,j]-(q[j]+lj*(y-Y0)); d['yc']=y; return d
if __name__=='__main__':
    T0=pd.read_parquet('../../holistic/match/trk_late.parquet',columns=['tag','event_id','arm','t_since_flash_ns','q_total','x_local','y_local','tanx','tany','low_charge','ntof_run','bunch','trg_arm','run','subrun']+[f'{k}_{a}' for a in 'ABCD' for k in('wmv','tw','wg','wboth','pmv','tp','pb','m')])
    T0=T0[(T0.t_since_flash_ns>=25e6)&~T0.low_charge.astype(bool)]; T0['tag']=T0.tag.astype(str); T0['run']=T0.run.astype(str).str[4:].astype(int)
    for a in 'ACD':
        t=T0[(T0.arm==a)&(T0.run>=84)]; t=t[~t.duplicated(['tag','event_id'],keep=False)]
        f=pd.read_parquet(f'../../holistic/tracks/cache/far_{a}.parquet',columns=['tag','ev','cosmic','ms','run','x_local','y_local','q_total','tanx','p0_x','p0_y','p0_z','d_x','d_y','d_z']); 
        off=f[f.cosmic].copy(); off=off[~off.duplicated(['tag','ev'],keep=False)]; miss(off,a).to_parquet(f'cache/off_trk_{a}.parquet')
        f=f[~f.cosmic&(f.ms>=24.9)]; f=f[~f.duplicated(['tag','ev'],keep=False)]
        m=t.merge(f[['tag','ev','p0_x','p0_y','p0_z','d_x','d_y','d_z']],left_on=['tag','event_id'],right_on=['tag','ev']); m['ms']=m.t_since_flash_ns/1e6; m=miss(m,a)
        o={'wmv_'+a:'wmv','tw_'+a:'tw','wg_'+a:'wg','wboth_'+a:'wboth','pmv_'+a:'pmv','tp_'+a:'tp','pb_'+a:'pb','m_'+a:'own'}; b={'A':'C','C':'A','D':'B'}[a]; o.update({'wmv_'+b:'owmv','tw_'+b:'otw','pmv_'+b:'opmv','tp_'+b:'otp','wg_'+b:'owg','m_'+b:'oown'}); m=m.rename(columns=o)
        m=m[[c for c in m if c[-2:] not in('_A','_B','_C','_D') and c not in('low_charge','ev','t_since_flash_ns','arm')]]; m.to_parquet(f'cache/base_{a}.parquet'); k=m.own; print(a,len(t),len(m),'own',k.mean().round(3),'median s %.1f, core s68 %.1f, median ya %.1f'%(m.s[k].median(),(m.s[k].quantile(.84)-m.s[k].quantile(.16))/2,m.ya[k].median()),'far60 own %.4f all %.4f, doca>60 %.4f'%((m.s[k].abs()>60).mean(),(m.s.abs()>60).mean(),(m.doca[k].abs()>60).mean()),'off',len(off),flush=True)
