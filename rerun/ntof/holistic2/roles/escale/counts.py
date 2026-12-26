"""counts.py -- inverse counting: for each bar the light L(mV) that gives the same 12B rate above threshold as the simulation, for a common number of decays N per bunch-set (all bars see the same source). Resolution a from the shape fit (default .33). -> counts.csv"""
from stage1 import *; a=float(os.environ.get('RES',.33)); b12,n=sim('b12_[0-9]'); rng=np.random.default_rng(3); inv_s={v:k for k,v in SIM.items()}; T=[]; prot=D['meta'][:,1].sum(); LMV=np.array([60,80,100,120,140,160,200,250,300,400.]); dec=.7289-.2535   # share of decays (tau 29.14) in 40-78 ms of those after ...: exp(-40/29.14)-exp(-78/29.14)
fr=np.exp(-40/29.14)-np.exp(-78/29.14)
for b in BARS:
    s=bars(b12,[inv_s[ARM.index(b[0])]],'LR'[int(b[1])-1],emin=.3); s=s[s[:,0]>s[:,7]]; W=b12[s[:,9].astype(int)][:,[17,20,23,26]].max(1); s=s[W>.36]; L=np.sort(smear(light(s),rng.normal(size=(8,len(s))),a,.05).ravel())[::-1]
    ed=np.r_[LMV,5000.]; y,v=b12data(b,ed); c=np.cumsum(y[::-1])[::-1]/prot/fr; e=np.sqrt(np.cumsum(v[::-1])[::-1])/prot/fr
    for m,q,z in zip(LMV,c,e):
        r=dict(bar=b,mV=m,rate=q,err=z)
        for N in(630,800,1000,1200): i=int(q/N*n*8); r[f'k{N}']=m/L[min(i,len(L)-1)] if i<len(L) else np.nan
        T.append(r)
T=pd.DataFrame(T); T.to_csv(H+'counts.csv',index=False)
for N in(630,800,1000,1200): print('N =',N,'decays per 7e12 p: mV/MeV'); print(T.pivot(index='bar',columns='mV',values=f'k{N}').round(1).to_string())
print(T.pivot(index='bar',columns='mV',values='rate').round(3).to_string()); print(KMU)
