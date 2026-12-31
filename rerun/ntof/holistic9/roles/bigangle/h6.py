"""h6.py -- unskimmed Geant4 (7 x 3e5 decays): per own trigger with track, second tracks in a neighbour with / without wall pulse, and wall pulses with / without track; against data per trigger."""
import pandas as pd,numpy as np,os,sys
os.chdir('/media/ucla/work/ntof_pass2/holistic4/pairs2'); sys.path.insert(0,'.'); import simlib as S
X='/media/ucla/work/ntof_pass2/holistic3/xs/nosheet/sim/'; bs=[X+x for x in ('B2_1','pubd_1','meas_1','meas_2','drawn_1','drawn_2','A2_1')]; d,N=S.read(bs); T=[]
for i,b in enumerate(bs): t=pd.read_parquet(b+'_tracks.parquet'); t['id']=i*10**8+t.event; T.append(t[t.w_hi-t.w_lo>=20])
T=pd.concat(T); T['g']=(T.tu.abs()<.5)&(T.tv.abs()<.5); x=d[d.tr&d.trk][['id','arm','tr']]; w=d[d.wall][['id','arm']].assign(wall=True); L=np.array(list('DBAC')); nt=pd.Series(L[x.arm]).value_counts()
bad=lambda a,b:(a==b)|((a+b)==1)|((a+b)==5)
s=T.sort_values(['g','ke'],ascending=False).drop_duplicates(['id','arm']); j=x[['id','arm']].merge(s[['id','arm','g','ke']],on='id',suffixes=('1','2')); j=j[~bad(j.arm1,j.arm2)].merge(w.rename(columns=dict(arm='arm2')),on=['id','arm2'],how='left'); j['wall']=j.wall.fillna(False).astype(bool)
v=x[['id','arm']].merge(w,on='id',suffixes=('1','2')); v=v[~bad(v.arm1,v.arm2)]; v=v.merge(j[['id','arm2','g']],on=['id','arm2'],how='left')
print('triggers',nt.to_dict()); j['lab']=[L[a]+'>'+L[b] for a,b in zip(j.arm1,j.arm2)]; v['lab']=[L[a]+'>'+L[b] for a,b in zip(v.arm1,v.arm2)]; tr=lambda l:nt[l[0]]
r=[]
for l in ('A>B','A>D','B>A','B>C','C>B','C>D','D>A','D>C'): a=j[j.lab==l]; q=v[v.lab==l]; r.append(dict(lab=l,gate_wall=(a.g&a.wall).sum(),gate_nowall=(a.g&~a.wall).sum(),steep_wall=(~a.g&a.wall).sum(),steep_nowall=(~a.g&~a.wall).sum(),wall=len(q),wall_notrack=q.g.isna().sum(),wall_per_trg=len(q)/tr(l),e=len(q)**.5/tr(l),gate_per_trg=a.g.sum()/tr(l)))
print(pd.DataFrame(r).round(5).to_string()); print('ke of gate tracks without wall',np.percentile(j.ke[j.g&~j.wall],[16,50,84]).round(2),'with',np.percentile(j.ke[j.g&j.wall],[16,50,84]).round(2))
