"""den.py -- test (2): trigger list and denominators against raw counts; numerator/denominator consistency"""
from cm import *; import pandas as pd,numpy as np,json,pyarrow.parquet as pq
from sept26_prelim_analysis import pass1_tracks as P
E=np.array([1.05,2,4,8,12,16,20,26,35,50,74]); 
# own count over all lists
R=[];c=['tag','event_id','burst','t_burst_ns','t_wall','ntof_run','bunch','in_bunch','intensity_e10','has_beam','t_since_flash_ns','is_flash','no_mm_hit','has_flags','trig_A','trig_B','trig_C','trig_D','reason']; pulses=[]; tot=0; ids=[]; mix=[]
for f in sorted(glob.glob(TR+'*.parquet')):
    k=os.path.basename(f)[9:-8]; t=pd.read_parquet(f,columns=c); tot+=len(t); ids.append((k,len(t),t.event_id.min(),t.event_id.max(),t.event_id.nunique()))
    ok=t.in_bunch&t.has_beam&(t.intensity_e10>50); q=t[ok]; b=q.drop_duplicates(['ntof_run','bunch'])[['ntof_run','bunch','intensity_e10']].assign(key=k); pulses.append(b)
    # two bursts in one bunch, or two bunches in one burst
    n2=q.groupby(['ntof_run','bunch']).burst.nunique().gt(1).sum(); i=np.digitize(q.t_since_flash_ns/1e6,E)-1; m=~q.is_flash&(i>=0)&(i<len(E)-1); 
    for lab,s in(('rec',m),('hit',m&~q.no_mm_hit),('unk',m&~q.has_flags),*[(a,m&q[f'trig_{a}']) for a in 'ABCD']): R.append(dict(key=k,what=lab,**{str(z):v for z,v in enumerate(np.bincount(i[s],minlength=len(E)-1))}))
    # numerator check: gated tracks with a time in the range whose event is not counted by the denominator
    d=pd.read_parquet(R4+f'tracks_{k}.parquet',columns=['event_id','arm','gated','t_since_flash_ns','hv_ok']); d=d[d.gated&d.t_since_flash_ns.between(1.05e6,74e6)]; j=q.set_index('event_id').reindex(d.event_id); x=j.t_wall.isna().to_numpy(); e2=np.digitize(d.t_since_flash_ns/1e6,E)!=np.digitize(j.t_since_flash_ns/1e6,E); mix.append(dict(key=k,double=int(n2),gated=len(d),not_in_den=int(x.sum()),other_slice=int((e2&~x).sum()),is_flash=int(j.is_flash.fillna(False).astype(bool).sum())))
R=pd.DataFrame(R);pu=pd.concat(pulses);mix=pd.DataFrame(mix);ids=pd.DataFrame(ids,columns='key n lo hi uniq'.split()); own=R.groupby('what')[[str(z) for z in range(len(E)-1)]].sum(); R.to_csv('den_sub.csv',index=False); mix.to_csv('den_mix.csv',index=False)
print('rows',tot,'ids unique in each sub-run',(ids.n==ids.uniq).all(),'id holes',int((ids.hi-ids.lo+1-ids.n).sum()),'in',int(((ids.hi-ids.lo+1)!=ids.n).sum()),'sub-runs'); print(ids[(ids.hi-ids.lo+1)!=ids.n].to_string())
d=P.denominators(E); print('n_recorded theirs-mine',(d.n_recorded.to_numpy()-own.loc['rec']).tolist(),'hit',(d.n_with_hit.to_numpy()-own.loc['hit']).tolist(),'unknown',(d.arm_unknown.to_numpy()-own.loc['unk']).tolist())
for a in 'ABCD': x=P.denominators(E,arm=a); print(a,'n_arm theirs/mine',np.round(x.n_arm.to_numpy()/own.loc[a].to_numpy(),5).tolist(),'pulses',x.pulses[0])
u=pu.drop_duplicates(['ntof_run','bunch']); print('pulses',len(pu),'unique over sub-runs',len(u),'protons %.5g'%(u.intensity_e10.sum()*1e10),'theirs',d.pulses[0],'%.5g'%d.protons[0])
X=pd.read_parquet('/media/ucla/work/ntof_pass2/holistic/match/ntof_index.parquet'); z=u.assign(nt=u.ntof_run.astype(int),bn=u.bunch.astype(int)).merge(X,left_on=['nt','bn'],right_on=['ntof_run','BunchNumber'],how='left'); print('n_TOF index: missing',z.PulseIntensity.isna().sum(),'protons %.5g'%z.PulseIntensity.sum(),'max rel diff',(z.PulseIntensity/z.intensity_e10/1e10-1).abs().max())
print(mix[['double','gated','not_in_den','other_slice','is_flash']].sum()); print(mix.sort_values('not_in_den',ascending=False).head(8).to_string())
