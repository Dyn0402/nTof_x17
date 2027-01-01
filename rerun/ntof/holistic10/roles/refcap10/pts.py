"""pts.py <3he|none> -- own capture points: neutron-only runs for every decade of the source energy, absolute weights npulse/n (per 7e12 p); all captures 1.008-20 ms. Compared per place, element and < / > 2 eV with the ROOM1231 tallies. -> run/pts_<tg>.parquet, points.csv"""
import sys,os,glob,re,numpy as np,pandas as pd,uproot
tg=sys.argv[1]; sys.argv=['x']; sys.path[:0]=['/media/ucla/work/ntof_pass2/holistic3/room']; import ana
B='/home/dylan/.claude-alexandra/jobs/8c4d8ffe/tmp/refcap10/run/'; C='/media/ucla/work/ntof_pass2/holistic10/room10/cache/'
s_=open('/media/ucla/work/ntof_pass2/holistic3/ref3/room2/build.py').read(); exec(s_[s_.index('REG=['):s_.index("if __name__")])
P=[]; N={}
for f in sorted(glob.glob(B+f'p_{tg}_*_clu.root')):
    L=open(f.replace('_clu.root','.log')).read()
    if 'Run Summary' not in L: print('unfinished',f); continue
    n=int(re.search(r'Run Summary \(score\): events (\d+)',L)[1]); m=re.search(r'E=\[([\d.e+-]+), ([\d.e+-]+)\] eV',L); k=(float(m[1]),float(m[2])); N[k]=N.get(k,0)+n
    x=uproot.open(f)['cap'].arrays(library='pd'); v=pd.read_csv(f.replace('_clu.root','_vols.csv'),keep_default_na=False).set_index('vol'); x['name']=x.vol.map(v['name']); x['tag']=x.vol.map(v.tag); x=x[(x.t>1.008e6)&(x.t<2e7)]; P.append(x.assign(lo=k[0],hi=k[1]))
P=pd.concat(P,ignore_index=True); P['W']=[ana.npulse(a,b)/N[a,b] for a,b in zip(P.lo,P.hi)]; print(N)
u=P[['name','tag']].drop_duplicates(); r={(a,b):region(a,b) for a,b in u.itertuples(index=False)}; P['reg']=[REG.index(r[k]) for k in zip(P['name'],P.tag)]; P.to_parquet(B+f'pts_{tg}.parquet')
t=pd.read_parquet(C+dict(none='new_none_171_tal.parquet').get(tg,'new_3He_141_tal.parquet')); t=t[t.kind==1]; l=np.log(1e-3*10**((t.tb.to_numpy()-1)/8)); W=np.log(10)/8; fr=np.clip((np.minimum(np.log(20),l+W)-np.maximum(np.log(1.008),l))/W,0,1); t=t.assign(c=t.nw*fr,e=t.v*fr); u=t[['name','tag']].drop_duplicates(); r={(a,b):region(a,b) for a,b in u.itertuples(index=False)}; t['reg']=[REG.index(r[k]) for k in zip(t['name'],t.tag)]
PL=lambda r:np.where(r<=5,'set-up',np.where(r==6,'floor','hall')); O=[]
for (pl,hi),g in P.assign(pl=PL(P.reg),fast=P.lo>1).groupby(['pl','fast']):
    q=t[(PL(t.reg)==pl)&((t.lo>1)==hi)]
    for nm,z in(('H',[1]),('Al',[13]),('Fe',[26]),('Cu',[29]),('Si',[14]),('all',None)):
        a=g if z is None else g[g.Z.isin(z)]; b=q if z is None else q[q.Z.isin(z)]; O.append(dict(place=pl,fast=hi,el=nm,mine=a.W.sum(),err=(a.W**2).sum()**.5,room=b.c.sum(),points=len(a)))
O=pd.DataFrame(O); O['ratio']=O.mine/O.room; O.to_csv(f'points_{tg}.csv',index=False); print(O.round(3).to_string())
