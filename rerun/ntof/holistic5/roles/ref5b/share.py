"""share.py -- which captures the simulated 28Al pulses (1-4.5 MeV, tube resolution) stand for: place x capture time x direct/wandered. Per volume and beam-energy decade the classes follow the prompt Al-capture pulses. -> share.csv"""
import numpy as np,pandas as pd,glob
B='/media/ucla/work/ntof_pass2/holistic3/ref3/room2/build.py'; b_=open(B).read(); exec(b_[b_.index('REG='):b_.index("if __name__")])
V=pd.concat([pd.read_csv(f)[['vol','name','tag','mat']].drop_duplicates() for f in glob.glob('/media/ucla/work/ntof_pass2/holistic3/room/eos/nplate/nph_*_00[0-9]_tally.csv.gz')]).drop_duplicates('vol').set_index('vol')
d=pd.read_parquet('../chain/dec_nph.parquet'); d=d[(d.A==28)&d.Z.isin([13,14])]; rng=np.random.default_rng(3)
sm=lambda e:e*(1+.12*rng.standard_normal(e.shape)/np.sqrt(np.maximum(e,.05)))
n=0
for c in('p0','p1'):
    for r in range(6): x=sm(d[c].to_numpy(float)); n=n+((x>1)&(x<4.5))/6
d=d.assign(n=n*d.w,bn=n,name=d.vol.map(V.name),tag=d.vol.map(V.tag),mat=d.vol.map(V.mat)); print('28Al pulses 1-4.5 MeV, smeared .12/sqrt(E):',d.n.sum().round(),'+-',np.sqrt((d.bn*d.w**2).sum()).round(1),'parent made by (n,g) or Si(n,p): fast part E0>1e5:',d[d.E0>1e5].n.sum().round(1))
d['reg']=[region(a,b) if isinstance(a,str) else '?' for a,b in zip(d.name,d.tag)]
p=pd.read_parquet('../chain/prompt_nph.parquet'); p=p[(p.kind==1)&(p.Z==13)]; ms=p.st/1e6; dl=ms-72.2985*19.5/np.sqrt(p.E0)*1e-3
p['c']=np.select([ms<1,(ms<20)&(dl<1),ms<20,dl<1],['a <1 ms','b 1-20 dir','c 1-20 wand','d >20 dir'],'e >20 wand'); p['reg']=[region(a,b) if isinstance(a,str) else '?' for a,b in zip(p.vol.map(V.name),p.vol.map(V.tag))]
CL=sorted(p.c.unique()); O={}
def shares(q): g=q.groupby('c').w.sum().reindex(CL).fillna(0); return (g/g.sum()).to_numpy()
G={k:g for k,g in p.groupby(['vol','lo'])}; GR={k:g for k,g in p.groupby(['reg','lo'])}; GL={k:g for k,g in p.groupby('lo')}
A=np.zeros((len(d),len(CL)));u=0; nm=d[['vol','reg','lo','n']].groupby(['vol','reg','lo']).n.sum(); R=[]
for (v,r,lo),x in nm.items():
    g=G.get((v,lo)); 
    if g is None or len(g)<15: g=GR.get((r,lo))
    if g is None or len(g)<5: g=GL[lo]; u+=x
    R.append((V.name.get(v),r,lo,*(x*shares(g))))
R=pd.DataFrame(R,columns=['name','reg','lo']+CL); T=R.groupby('reg')[CL].sum(); T.loc['ALL']=T.sum(); T['sum']=T.sum(axis=1); print(T.round(1).to_string()); T.to_csv('share.csv'); print('fallback pulses',round(u,1)); 
print('by decade',R.groupby('lo')[CL].sum().round(1).to_string())
print(d.groupby('name').n.sum().sort_values(ascending=False).head(25).round(1).to_string())
q=p[(p.st/1e6).between(1.008,19.95)]; m=q[['p0','p1']]; q=q.assign(h=((m>3)&(m<7)).sum(1)*q.w); print('hard pulses of Al by class and region'); print(q.groupby(['reg','c']).h.sum().unstack().round(1).to_string())
print('wrap of the bars: parent 13 vs 14',d[d.name.astype(str).str.contains('ScintAl')].groupby('Z').n.sum())
