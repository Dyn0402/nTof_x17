"""All triggers >=25 ms (no track asked), sampled sub-runs: per arm wall-group sums and plastic energies, on and off window. -> data_alltrig_t5.parquet"""
import pandas as pd,numpy as np,glob,json
K={'A1':38.55,'A2':42.87,'C1':71.22,'C2':68.25,'D1':45.64,'D2':58.01,'B1':50.,'B2':50.}; W={'A':92.77,'C':129.62,'D':124.64,'B':120.}
fs=sorted(glob.glob('/media/ucla/work/ntof_pass2/ana/slim/ntof_hits_run_*_????.parquet'))[3::6]; O=[]
for f in fs:
    h=pd.read_parquet(f,columns=['eventId','det','detn','tof','dt_ns','amp','is_control']); h=h[h.is_control==0]
    t=(h.tof-h.dt_ns).groupby(h.eventId).median(); h=h[h.eventId.isin(t.index[(t>=5e6)&(t<80e6)])]; h=h[h.det<8]; h['arm']=h.det%4; h['mv']=h.amp*.0306; r=None
    for lab,lo,hi in (('on',-100,60),('off',-560,-400)):
        x=h[(h.dt_ns>=lo)&(h.dt_ns<=hi)]; m=x.groupby(['eventId','arm','det','detn']).mv.max().reset_index(); m['c']=np.where(m.det<4,'w','p')+m.detn.astype(str); m=m.pivot_table(index=['eventId','arm'],columns='c',values='mv').reindex(columns=[f'w{i}' for i in range(1,9)]+['p1','p2']); m.columns=[f'{c}_{lab}' for c in m.columns]
        r=m if r is None else r.join(m,how='outer')
    r=r.reset_index(); r['sub']=f.split('ntof_hits_')[1][:-8]; 
    for lab in('on','off'):
        for g in range(4): r[f'g{g}_{lab}']=np.where(r[f'w{2*g+1}_{lab}'].notna()&r[f'w{2*g+2}_{lab}'].notna(),r[f'w{2*g+1}_{lab}']+r[f'w{2*g+2}_{lab}'],0.)
    r['t']=r.eventId.map(t)/1e6; O.append(r[['sub','eventId','arm','t']+[f'g{g}_{l}' for l in('on','off') for g in range(4)]+['p1_on','p2_on','p1_off','p2_off']].fillna(0))
D=pd.concat(O,ignore_index=True); D.to_parquet('data_alltrig_t5.parquet'); print(len(fs),len(D),D.groupby('sub').eventId.nunique().sum())
