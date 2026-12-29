"""cap1.py -- task 1: simulated non-hydrogen captures per element and volume at 1.0079-19.95 ms, hard pulses (3-7 MeV true deposit, xs weights) per 7e12 p -> cap1_vol.csv, cap1_el.csv"""
import numpy as np,pandas as pd,glob,re
B='/media/ucla/work/ntof_pass2/holistic3/ref3/room2/build.py'; b_=open(B).read(); exec(b_[b_.index('REG='):b_.index("if __name__")])
W=pd.read_csv('/media/ucla/work/ntof_pass2/holistic3/xs/cap/reweight_capture.csv').pivot(index='Z',columns='Edep_lo',values='weight').ffill(axis=1).clip(.1,8).fillna(1.); LU=np.ones((120,24))
for z in W.index: LU[z]=W.loc[z].to_numpy()
SY={5:'B',6:'C',7:'N',8:'O',11:'Na',13:'Al',14:'Si',19:'K',20:'Ca',24:'Cr',25:'Mn',26:'Fe',28:'Ni',29:'Cu',30:'Zn',82:'Pb',1:'H',2:'He'}
A=[];EL=[]
for s,p in(('npn','none'),('b4n','B4C'),('nph','3He')):
    V=pd.concat([pd.read_csv(f)[['vol','name','tag','mat']].drop_duplicates() for f in glob.glob(f'/media/ucla/work/ntof_pass2/holistic3/room/eos/{"b4n" if s=="b4n" else "nplate"}/{s}_*_00[0-9]_tally.csv.gz')]).drop_duplicates('vol').set_index('vol')
    o=pd.read_parquet(f'prompt_{s}.parquet'); o=o[(o.t>1.0079e6)&(o.t<19.95e6)&(o.kind!=2)&(o.Z!=1)]; n=0;n0=0
    for c in('p0','p1'):
        e=o[c].to_numpy(); w=np.where(o.kind==1,LU[o.Z,np.minimum((e*2).astype(int),23)],1.); h=(e>3)&(e<7); n=n+h*w*o.w; n0=n0+h*o.w
    o=o.assign(hard=n,h0=n0,name=o.vol.map(V.name)); t=pd.read_parquet(f'tal_{s}.parquet'); t=t[(t.kind==1)&(t.tb>=25)&(t.tb<=35)&(t.Z!=1)].copy(); t['nw']*=np.where(t.tb==35,.45,1)
    a=pd.concat([o.groupby(['Z','name']).hard.sum(),t.groupby(['Z','name']).nw.sum()],axis=1).fillna(0); a=a.reset_index(); a['target']=p; tg=dict(zip(t.name,t.tag)); a['reg']=[region(x,tg.get(x,'setup')) for x in a.name]; A.append(a)
    print(p,'hard non-H',round(o.hard.sum(),1),'unweighted',round(o.h0.sum(),1),'inelastic/prompt kinds not counted')
A=pd.concat(A); A.to_csv('cap1_vol.csv',index=False); g=A.groupby(['Z','target'])[['hard','nw']].sum().unstack().round(1); g.index=[SY.get(z,z) for z in g.index]; print(g[g.hard.sum(axis=1)>1].to_string())
g=A.groupby(['reg','target'])[['hard','nw']].sum().unstack(); print(g.round(0).to_string())
a=A.assign(el=A.Z.map(SY)).pivot_table(index=['el','name'],columns='target',values=['hard','nw'],aggfunc='sum').fillna(0); a['eff3He']=a['hard','3He']/a['nw','3He']; print(a.sort_values(('hard','3He'),ascending=False).head(45).round(4).to_string())
