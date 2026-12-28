"""src_table.py <dir> <sub> <regex of tags>: singles by source (tag of the volume, element) in 1-20 ms, per pulse"""
import sys,re,os,numpy as np,pandas as pd; from ana import clu,jobs,npulse,halo_n,T0,T1
D,sub,rx=sys.argv[1:4]; J=jobs([sub]); n={}; F=[]
for t,j in J.items():
    if re.search(rx,t) and os.path.exists(f'{D}/{t}_clu.root'): n[(j['lo'],j['hi'])]=n.get((j['lo'],j['hi']),0)+j['n']
VT=None
for t,j in J.items():
    if not(re.search(rx,t) and os.path.exists(f'{D}/{t}_clu.root')): continue
    d=clu(f'{D}/{t}_clu.root'); d=d[(d.ms>=T0)&(d.ms<T1)&(d.kind!=3)]; d['w']=(halo_n(j['opt'],j['lo'],j['hi']) if '--halo@' in j['opt'] else npulse(j['lo'],j['hi']))/n[(j['lo'],j['hi'])]; F.append(d)
d=pd.concat(F); d['H']=((d[['p0','p1']]>1)&(d[['p0','p1']]<1.75)).sum(axis=1); d['hard']=((d[['p0','p1']]>3)&(d[['p0','p1']]<7)).sum(axis=1)
V=pd.read_csv(os.environ.get('VOLS','sim/geo1_vols.csv'),keep_default_na=False); d['tag']=d.vol.map(dict(zip(V.vol,V.tag))); d['name']=d.vol.map(dict(zip(V.vol,V.name)))
for by in(['tag'],['Z'],['tag','name']):
    g=d.groupby(by).apply(lambda q:pd.Series(dict(H=(q.H*q.w).sum(),eH=((q.H*q.w)**2).sum()**.5,hard=(q.hard*q.w).sum(),eh=((q.hard*q.w)**2).sum()**.5,trig=(q.trig*q.w).sum())),include_groups=False).sort_values('H',ascending=False); print(g.head(14).round(0).to_string())
