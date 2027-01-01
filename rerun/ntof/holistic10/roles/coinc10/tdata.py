"""tdata.py -- partners of tracks: best track of A or C (own trigger, |tan| < .5), on / off the capsule (40 mm in x), early 3-16 ms and late 34-74 ms; pulses in the other arms from the n_TOF hit lists (+-1 us): plastics > .5 MeV (scint_cal, prod), wall groups > .3 MeV (both ends). window +-15 ns round the peak, accidentals 100-900 ns both sides. -> tdata.csv, thist.npz"""
import numpy as np,pandas as pd,glob,json; from ntof_calorimetry import scint_cal as sc; from coin import EB,WB,OPP
from multiprocessing import Pool
C='/media/ucla/work/ntof_pass1/context_r2/slim/'; F=json.load(open('/home/dylan/PycharmProjects/nTof_x17/mx_july_beam_qa/calib/adc_to_mv_run224524.json'))['factors']; NP=len(EB)-1; NK=NP+len(WB)-1
def load():
    d=pd.read_parquet('/media/ucla/work/ntof_pass2/holistic4/captrk/trk.parquet',columns=['tag','event_id','arm','x_local','tanx','tany','ms','nrun','intensity_e10','trig_this_arm','point_like','q_total','t_arr_ns'],filters=[('arm','in',['A','C']),('ms','>',3.)]); d=d[~d.point_like&d.trig_this_arm&(d.intensity_e10>50)&d.t_arr_ns.between(-150,300)].sort_values('q_total',ascending=False,kind='stable').drop_duplicates(['tag','event_id','arm']); d['px']=d.x_local-239.6*d.tanx
    for a in 'AC': m=d.arm==a; d.loc[m,'px']-=d.px[m&d.ms.between(40,74)].median()
    d['win']=np.select([d.ms.between(3,16),d.ms.between(34,74)],[0,1],-1); d=d[d.win>=0]; d['off']=(d.px.abs()>40).astype(int); d['pre']=d.tag.str[:12]; return d
def one(a):
    f,t=a; h=pd.read_parquet(f,columns=['eventId','family','arm','detn','dt_ns','amp','is_control']); h=h[(h.is_control==0)&h.eventId.isin(t.event_id)]; h['family']=h.family.astype(str); h['arm']=h.arm.astype(str); O=[]
    p=h[h.family=='PSS']; q=[]
    for (ar,dn),g in p.groupby(['arm','detn']): q.append(pd.DataFrame(dict(event_id=g.eventId,a2=ar,ch=dn,dt=g.dt_ns,E=sc.plastic_MeV(g.amp*F['PSS'+ar][str(dn)],ar+str(dn),period='prod')[0],kind=0)))
    w=h[h.family=='WAL']; w=w.assign(g=(w.detn-1)//2,end=(w.detn-1)%2); u=w[w.end==0].merge(w[w.end==1],on=['eventId','arm','g'],suffixes=('','2')); u=u[(u.dt_ns-u.dt_ns2).abs()<30]
    for (ar,g_),g in u.groupby(['arm','g']): q.append(pd.DataFrame(dict(event_id=g.eventId,a2=ar,ch=g_+1,dt=.5*(g.dt_ns+g.dt_ns2),E=sc.wall_MeV(g.amp*F['WAL'+ar][str(2*g_+1)]+g.amp2*F['WAL'+ar][str(2*g_+2)],ar+str(g_+1))[0],kind=1)))
    q=pd.concat(q); own=q[(q.kind==0)].merge(t[['event_id','arm']],on='event_id'); fr=own[(own.arm==own.a2)&(own.dt.abs()<60)&(own.E>1.)].event_id.nunique()/t.event_id.nunique(); q=q if fr>.85 else q.iloc[:0]; t=t if fr>.85 else t.iloc[:0]; q=q[q.E>np.where(q.kind==0,.5,.3)]; return t[['event_id','arm','win','off','ms']].merge(q,on='event_id'),t.groupby(['arm','win','off']).size(),fr
if __name__=='__main__':
    d=load(); print(d.groupby(['arm','win','off']).size().unstack()); J=[]
    for r,g in d.groupby('nrun'):
        pr=sorted(g.pre.unique()); fs=sorted(glob.glob(C+f'ntof_hits_run_{r}_*.parquet')); mx=[pd.read_parquet(f,columns=['eventId']).eventId.max() for f in fs]; gm=g.groupby('pre').event_id.max()
        for p in pr:                                    # file with the smallest last event >= last event of the track tag and nearest in order
            c=sorted((mx[i]-gm[p],i) for i in range(len(fs)) if mx[i]-gm[p]>=0)
            if c and c[0][0]<1500: J.append((fs[c[0][1]],g[g.pre==p]))
    print('matched groups',len(J),'of',d.groupby(['nrun','pre']).ngroups,'tracks',sum(len(t) for _,t in J),'of',len(d))
    with Pool(2) as P: Z=P.map(one,J,chunksize=4); R=pd.concat([z[0] for z in Z],ignore_index=True); print('groups accepted',sum(z[2]>.85 for z in Z),'own-arm fractions of the rejected',sorted(round(z[2],2) for z in Z if z[2]<=.85))
    R.to_parquet('tpairs.parquet'); n=pd.concat([z[1] for z in Z if len(z[1])]).groupby(level=[0,1,2]).sum().rename('n').reset_index(); n.to_csv('tn.csv',index=False)
    own=R[R.arm==R.a2]; print(own.groupby(['kind','a2','ch']).dt.median().round(1).to_string())
