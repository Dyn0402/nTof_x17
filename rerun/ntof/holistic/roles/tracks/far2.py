"""far2.py -- far.py's table with the cosmic rate taken as gated tracks per second of beam-off time (acquisitions x 5.01 min, minus none), beam live time = bunches x slice (dead time after 25 ms ~3-5 %, not corrected).  Uncertainty: binomial + 5 % on the cosmic rate."""
import numpy as np,pandas as pd,csv
reg=[r for r in csv.DictReader(open('/home/dylan/PycharmProjects/nTof_x17/rerun/ntof/ntof_registry.csv')) if r['rclass']=='cosmic' and int(r['run'])>=83 and r['excluded']!='True' and r['clean_beam_off']=='True' and r['beam_state']=='none']; tags={r['tag'] for r in reg}; from collections import Counter
nb=259344; bins=[8,12,16,20,25,35,50,74]; rows=[]; H={}
for a in 'ACD':
    d=pd.read_parquet(f'cache/far_{a}.parquet'); C=d[d.tag.isin(tags)]; k=C.groupby('tag').size(); full=k.index
    T=300.6*len(tags); print(a,'beam-off tags',len(tags),'with tracks',len(full),'T',T/3600,'h; tracks/s',len(C)/T,'median per tag',k.median(),'far60 share',(C.s.abs()>60).mean())
    r=[(C.s.abs()>x).sum()/T for x in (0,40,60,100)]; rw=((C.s.abs()>60)).sum()/T
    for i in range(7):
        g=d[(~d.cosmic)&(d.ms>=bins[i])&(d.ms<bins[i+1])]; k=np.array([(g.s.abs()>x).sum() for x in (0,40,60,100)],float); nc=nb*(bins[i+1]-bins[i])*1e-3*np.array(r); u=k-nc
        rows.append(dict(arm=a,slice=f'{bins[i]}-{bins[i+1]}',n=k[0],cosmic_share=nc[0]/k[0],cosmic_share_far60=nc[2]/k[2],f40=u[1]/u[0],f60=u[2]/u[0],f100=u[3]/u[0],e60=np.hypot(np.sqrt(k[2]),.05*nc[2])/u[0],far60_per_ms_per_1e3bunch=u[2]/nb*1e3/(bins[i+1]-bins[i])))
R=pd.DataFrame(rows); R.to_csv('far_fraction.csv',index=False); print(R.round(4).to_string())
