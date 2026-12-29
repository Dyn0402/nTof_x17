"""src28.py -- where the simulated 28Al pulses come from; 28Al made per volume and time of capture; efficiency -> src28_*.csv"""
import numpy as np,pandas as pd,re
B='/media/ucla/work/ntof_pass2/holistic3/ref3/room2/build.py'; b_=open(B).read(); exec(b_[b_.index('REG='):b_.index("if __name__")])
for s in('nph','npn','b4n'):
    d=pd.read_parquet(f'dec_{s}.parquet'); d=d[(d.A==28)&d.Z.isin([13,14])]; t=pd.read_parquet(f'tal_{s}.parquet')
    # volume id -> name via tally of one job
    import glob; v=pd.read_csv(glob.glob(f'/media/ucla/work/ntof_pass2/holistic3/room/eos/{"b4n" if s=="b4n" else "nplate"}/{s}_th_000_tally.csv.gz')[0]); 
    V=pd.concat([pd.read_csv(f)[['vol','name','tag','mat']].drop_duplicates() for f in glob.glob(f'/media/ucla/work/ntof_pass2/holistic3/room/eos/{"b4n" if s=="b4n" else "nplate"}/{s}_*_00[0-9]_tally.csv.gz')]).drop_duplicates('vol').set_index('vol')
    n=((d.p0>1).astype(int)+(d.p1>1))*d.w; d=d.assign(n=n,name=d.vol.map(V.name),tag=d.vol.map(V.tag)); d['reg']=[region(a,b) if isinstance(a,str) else '?' for a,b in zip(d.name,d.tag)]
    al=t[(t.kind==4)&(t.Z==13)&(t.A==28)].copy(); al['reg']=[region(a,b) for a,b in zip(al.name,al.tag)]; ms=al.tb
    al['per']=np.select([al.tb<25,al.tb<=35,al.tb>35],['<1ms','1-20','>20'],'')
    g=pd.concat([d.groupby('reg').n.sum().rename('pulses>1'),al.groupby(['reg','per']).nw.sum().unstack().fillna(0)],axis=1).fillna(0); g['eff']=g['pulses>1']/g[['<1ms','1-20','>20']].sum(axis=1); print(s,d.n.sum().round()); print(g.round(5).to_string())
    a=pd.concat([d.groupby('name').n.sum().rename('p'),al.groupby('name').nw.sum(),d[d.lo<1].groupby('name').n.sum().rename('p_th')],axis=1).fillna(0); a['eff']=a.p/a.nw; print(a.sort_values('p',ascending=False).head(28).round(4).to_string())
