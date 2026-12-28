"""armcmp.py -- singles per arm for scale factors of the data energy scale; P(wall|plastic 3-5 MeV) in Geant4 by place of the capture"""
import os,sys,numpy as np,pandas as pd; HERE=os.getcwd(); sys.path[:0]=['/media/ucla/work/ntof_pass2/holistic/early']; from times import *; import ana
CF=['none','B4C','3He prod']; X={c:load(G[c]) for c in CF}; g=gains(X,X['3He prod'],list(MV),MV); ex=lambda a,b:np.exp(-a/29.14)-np.exp(-b/29.14); F=dict(none=.154,B4C=.314,**{'3He prod':1.}); TE,AE=X['none'][3:5]; ia,ib,il,im=np.searchsorted(TE,[.99,19.9,31.9,63.]); fl=ex(TE[ia],TE[ib])/ex(TE[il],TE[im])
os.chdir(HERE); M={}
for s,(D_,sub,pre) in dict(he=('eos/main','condor/main.sub','he_'),no=('eos/main','condor/main.sub','no_'),jn=('eos/july','condor/july.sub','jn_'),b4=('eos/main','condor/main.sub','b4_'),w20=('eos/wrap','condor/wrap.sub','w20_')).items():
    J={t:j for t,j in ana.jobs([sub]).items() if t.startswith(pre) and os.path.exists(f'{D_}/{t}_clu.root')}; n={}; d=[]
    for j in J.values(): n[j['lo']]=n.get(j['lo'],0)+j['n']
    for t,j in J.items(): x=ana.clu(f'{D_}/{t}_clu.root')[['p0','p1','gm','arm','ms','kind','vol','x','y','z']]; x['w']=ana.npulse(j['lo'],j['hi'])/n[j['lo']]; d.append(x)
    d=pd.concat(d); M[s]=d[(d.ms>=TE[ia])&(d.ms<TE[ib])&(d.kind!=3)]
W={'soft 1-1.75':(1,1.75),'1-2.5':(1,2.5),'hard 3-7':(3,7)}; A='ABCD'
for sc in(1.05,1.2,1.35):
    print('data scale',sc)
    for w,(a,b) in W.items():
        C=lambda c,arm,i,j:sum(np.diff(cum(X[c][1][k][:,i:j].sum((0,1)),AE/(MV[k]*sc*g[c,k][1]),np.array([a,b])))[0] for k in (f'PSS{arm}1',f'PSS{arm}2'))/X[c][2].sum()
        for c,ms in(('none',['jn']),('B4C',['b4']),('3He prod',['he','w20'])):
            D=np.array([C(c,x,ia,ib)-F[c]*fl*C('3He prod',x,il,im) for x in A])
            for s in ms:
                m=M[s]; v=np.array([sum((m.w*((m[p]>a)&(m[p]<b)&(m.arm=='DBAC'.index(x)))).sum() for p in('p0','p1')) for x in A]); print(f'  {w:12s} {c:8s}/{s:4s} arms',(D/v).round(2),'A+C',round((D[0]+D[2])/(v[0]+v[2]),2),'all',round(D.sum()/v.sum(),2))
print('P(wall > 0.3 | plastic) by distance of the capture from the capsule axis/centre [cm]')
d=pd.concat([M[s] for s in M]); print(d[['x','y','z']].describe().loc[['min','50%','max']]); u=10 if d.x.abs().max()>1000 else 1; r=np.sqrt(d.x**2+d.y**2+d.z**2)/u
for a,b in((1.5,2.5),(3,5),(5,7)):
    print(a,b,end=': ')
    for lo,hi in((0,8),(8,25),(25,40),(40,60),(60,120),(120,1000)):
        q=d[(r>=lo)&(r<hi)]; pm=q[['p0','p1']].max(axis=1); k=(pm>a)&(pm<b); n=k.sum(); p=(k&(q.gm>.3)).sum(); print(f'{lo}-{hi}: {p/max(n,1):.3f}+-{(p+1)**.5/max(n,1):.3f} (n {n})',end='; ')
    print()
for s in M:
    q=M[s]; rr=np.sqrt(q.x**2+q.y**2+q.z**2)/u; pm=q[['p0','p1']].max(axis=1); k=(pm>3)&(pm<7); print(s,'hard singles by distance',np.histogram(rr[k],[0,8,25,40,60,120,1000],weights=q.w[k])[0].round(0))
