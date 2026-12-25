"""cells.py -- wall group x plastic bar cells: share of triggers in crossed cells (outer group on one side, bar on the other: group 1 & bar 2, group 4 & bar 1), wall > 1.6 MIP, nothing in the gas, track; data early (8-14 ms, 12B+cosmics removed), late (45-74 ms), and every simulated source at the measured MeV edges -> cells.csv"""
import glob,json,numpy as np,pandas as pd
from un2 import R,E
from un3 import part
PE=np.array([[3.05,2.87],[1.80,2.43],[2.11,2.45],[2.83,2.20]]); WE=np.array([[.33,.32,.32,.35],[.32,.29,.28,.29],[.35,.32,.32,.34],[.31,.33,.32,.475]]); O=[]; rng=np.random.default_rng(2)
def row(src,a,g,trk,W,ng=np.nan,**k):       # g: 4x2 counts
    n=g.sum(); x=(g[0,1]+g[3,0])/n; O.append(dict(source=src,arm=a,n=n,crossed=x,outer=(g[0].sum()+g[3].sum())/n,wall16=W,track=trk,**k))
def sim(src,d,w='w',grp='g',nos=False):
    a=d.arm.to_numpy(); b=(d.bar.to_numpy()=='BackScintR').astype(int); g=d.g.to_numpy().astype(int); d=d.reset_index(drop=True); ws=d.w+rng.normal(size=len(d))*.15*np.sqrt(d.w*.4751); ps=d.p+rng.normal(size=len(d))*.18*np.sqrt(d.p*3.35); f=d[(ws>=WE[a,g])&(ps>=PE[a,b])].copy(); f['ws']=ws; f['b']=(f.bar=='BackScintR').astype(int); f['src']=src; return f
S={}
def old(k):
    d=pd.concat([pd.read_parquet(x) for x in sorted(glob.glob(f'g4/{k}_*.parquet'))]); G=d[['g0','g1','g2','g3']].to_numpy(); d['w']=G.max(1); d['g']=G.argmax(1); d['p']=d[['pL','pR']].max(axis=1); d['bar']=np.where(d.pL>=d.pR,'BackScintL','BackScintR'); return d
S['12B capsule']=sim('b',old('b12')); l=old('lib'); S['capture capsule Al']=sim('c',l[l.capture_vol=='He3Cap_Al']); S['capture other parts']=sim('c',l[l.capture_vol!='He3Cap_Al'])
for t in('dump','axis'):
    f=glob.glob(f'gsim/{t}_[0-9]*.parquet'); 
    if f: S['gamma '+t]=sim('g',pd.concat([pd.read_parquet(x) for x in f]))
for k,f in S.items():
    for a in [0,1,2,3,-1]:
        q=f if a<0 else f[f.arm==a]
        if len(q)<(8 if a<0 else 20): continue
        g=np.histogram2d(q.g,q.b,[np.arange(5),np.arange(3)])[0]; ex=dict(nogas=(q.gas==0).mean()); 
        
        if 'tw' in q:
            v=(q.tp-q.tw)[(q.tw<1e8)&(q.tp<1e8)&((q.tp-q.tw).abs()<12)]; ex.update(ndt=len(v),inward=(v<0).mean(),dt=v.mean(),dt_e=v.std()/max(len(v),1)**.5)
        row(k,'ABCD'[a] if a>=0 else 'all',g,(q.nlepok>0).mean(),(q.ws>1.6*.4751).mean(),**ex)
for a in 'ABCD':
    for nm,z in(('data 8-14 ms rest',0),('data 45-74 ms',2)):
        G=[part(f'{a}|{s}|g',8,14)[z].reshape(4,2) for s in(0,1)]; W=[part(f'{a}|{s}|W',8,14)[z] for s in(0,1)]
        for lab,i in(('trackless',[0]),('tracked',[1]),('all',[0,1])):
            if a=='D' and z==0 and i!=[0,1]: continue
            g=sum(G[k] for k in i); w=sum(W[k] for k in i); row(nm+' '+lab,a,g,G[1].sum()/(G[0]+G[1]).sum(),w[15:].sum()/w.sum())
O=pd.DataFrame(O); O.to_csv('cells.csv',index=False); print(O.round(3).to_string())
