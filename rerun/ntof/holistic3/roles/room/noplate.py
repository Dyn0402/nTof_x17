"""noplate.py -- with / without the outer aluminium plate of the SiPM wall: soft, hard, pairs > 3 MeV, P, triggers at the hardware edges (data scale 1.2), share with a chamber track -> noplate.csv"""
import os,numpy as np,pandas as pd; from ana import *
MV=dict(A=(37.6,40.9),B=(81.4,58.3),C=(76.5,65.6),D=(48.2,62.6)); PT=dict(A=120.,B=142.,C=160.,D=137.); WM=dict(A=29/85,B=37/122,C=40/120,D=40/125); a_='DBAC'
ED=np.array([[PT[x]/m/1.2 for m in MV[x]] for x in a_]); W=np.array([WM[x] for x in a_])
SETS={'3He 0.9 mm':('eos/main','condor/main.sub','he_'),'3He 2.0 mm':('eos/wrap','condor/wrap.sub','w20_'),'3He 2.0 mm no plate':('eos/nplate','condor/nplate.sub','nph_'),'none':('eos/july','condor/july.sub','jn_'),'none no plate':('eos/nplate','condor/nplate.sub','npn_'),'B4C':('eos/var2','condor/var2.sub','b4h_')}
O=[]
for s,(D_,sub,pre) in SETS.items():
    J={t:j for t,j in jobs([sub]).items() if t.startswith(pre) and os.path.exists(f'{D_}/{t}_clu.root')}; n={}; d=[]
    if not J: print(s,'no files'); continue
    for j in J.values(): n[j['lo']]=n.get(j['lo'],0)+j['n']
    for t,j in J.items(): x=clu(f'{D_}/{t}_clu.root')[['p0','p1','gm','pm','arm','ms','kind','ntr']]; x['w']=npulse(j['lo'],j['hi'])/n[j['lo']]; d.append(x)
    d=pd.concat(d); d=d[(d.ms>=T0)&(d.ms<20.3187)&(d.kind!=3)]; f=lambda v:(float((v*d.w).sum()),float(((v*d.w)**2).sum()**.5)); b=lambda lo,hi:((d[['p0','p1']]>lo)&(d[['p0','p1']]<hi)).sum(axis=1)
    wl=d.gm>W[d.arm]; hw=wl&((d.p0>ED[d.arm,0])|(d.p1>ED[d.arm,1])); q=dict(soft=b(1,1.75),hard=b(3,7),s3=b(3,8),pair3=(wl&(d.pm>3)&(d.pm<8)).astype(int),trig=hw.astype(int),trk=(hw&(d.ntr>0)).astype(int)); r=dict(set=s,jobs=len(J),decades=len(n))
    for k,v in q.items(): r[k],r['e_'+k]=f(v)
    r['P']=r['pair3']/r['s3']; r['e_P']=r['P']*r['e_pair3']/r['pair3']; r['tshare']=r['trk']/r['trig']; r['e_tshare']=r['e_trk']/r['trig']; O.append(r)
O=pd.DataFrame(O); O.to_csv('noplate.csv',index=False); pd.set_option('display.width',260); pd.set_option('display.max_columns',40); print(O.round(3).to_string(index=False))
