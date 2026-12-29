"""cand_bar.py -- same fit for groups of bars: does the missing-photon spectrum depend on the bars (compression)?"""
from cand import *; import cand as K
SEL={'A1A2B2':['A1','A2','B2'],'A2':['A2'],'A1A2B2C2':['A1','A2','B2','C2'],'B1C1D1D2':['B1','C1','D1','D2']}
for lab,bb in SEL.items():
    ii=[BARS.index(b) for b in bb]
    for p in per3:
        x=loadmc(p); b=bars(x); b=b[np.isin(b[:,4],ii)]; q=b[:,3].astype(int); tm=(b[:,1]>T[0])&(b[:,1]<T[1]); k1=x['kind'][q]==1; Zq=x['Z'][q]; h=k1&(Zq==1); f=lambda b,m:(np.histogram(b[m,0],E,weights=b[m,2])[0],np.histogram(b[m,0],E,weights=b[m,2]**2*4)[0])
        e=bars(loadmc(ES[p])); m=(e[:,1]>T[0])&(e[:,1]<T[1])&np.isin(e[:,4],ii); K.M[p]=(f(b,h&tm),f(b,~h&tm),f(e,m),f(b,k1&(Zq==13)&tm))
        for s in SC: K.DD[p,s]=[u.sum((0,1)) for u in cube(p,T,E,sc=s,bars_=bb)]
    print('=====',lab); R=[]
    for n in ['mix','F','V','Mn','C','Au','Cl','Ca','Al','Si','Zn','Fe','Ag','I','Ti']:
        for so in (0,1):
            if n=='mix' and so: continue
            s_=sfit if so else 1.; r={p:K.fit(p,[K.M[p][1][0]] if n=='mix' else [TZ[n]*s_]) for p in per3}; R.append((sum(r[p][0] for p in per3),n,so,r))
    for t,n,so,r in sorted(R,key=lambda u:u[0])[:14]: print('soft' if so else 'raw ',n.ljust(4),'%.0f'%t,' | '.join('%s %.0f sc %.2f edge %.1f H %.2f x %.0f'%(p,r[p][0],r[p][1],r[p][2],r[p][3][0],r[p][3][1]*(K.M[p][1][0] if n=='mix' else TZ[n]*(sfit if so else 1))[HA].sum()) for p in per3))
    for p in ('none','B4C','3He'): d,v=K.DD[p,1.]; h,n,g,_=K.M[p]; print(p,'data/(G4+edge)',d/(h[0]+n[0]+g[0]),'err',(np.sqrt(v+h[1]+n[1]+g[1])/(h[0]+n[0]+g[0]))[8:])
