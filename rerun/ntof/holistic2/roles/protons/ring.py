"""ring.py -- PulseIntensity source BCT477 against PS ring DC transformer (PR.DCAFTTRA) and TT2 transformers, n_TOF pulses, 8-20 h UTC of each day. Unit 1e10 p. -> ring.csv
selection: 477 > 250; every other monitor within 15 % of 477 (single destination, no splitting)."""
import numpy as np,pandas as pd,glob,os
V={'ring':'PR.DCAFTTRA_INTENSITY','b126':'F16.BCT.126_TOTAL_INTENSITY','b203':'F16.BCT.203_TOTAL_INTENSITY','b212':'F16.BCT.212_TOTAL_INTENSITY','b372':'F16.BCT.372_TOTAL_INTENSITY','p':'FTN.BCT.477_TOTAL_INTENSITY'}
R=[]
for d in sorted({os.path.basename(f)[1:11] for f in glob.glob('nxo/R*.npz')}):
    S={}
    for k,v in V.items():
        f=f'nxo/R{d}__{v}.npz'
        if os.path.exists(f): z=np.load(f); S[k]=pd.Series(z['v'].astype(float),index=np.round(z['t'],2)).groupby(level=0).last()
    if 'p' not in S: continue
    D=pd.DataFrame(S).dropna(subset=['p']); D=D[D.p>250]
    if 'ring' not in D: continue
    D=D[(D.p/D.ring-1).abs()<.15]
    for c,q in (('par',D[D.p<600]),('ded',D[D.p>=600])):
        if len(q)<50: continue
        r=dict(day=d,cl=c,n=len(q),p=q.p.median(),ring=q.ring.median())
        for k in('ring','b126','b203','b212','b372'):
            if k in q:
                x=(q.p/q[k]).dropna(); x=x[(x-x.median()).abs()<.08]; r['p/'+k]=x.median(); r['s_'+k]=(np.percentile(x,84)-np.percentile(x,16))/2 if len(x) else np.nan
        if 'b126' in q: r['b126/ring']=(q.b126/q.ring).median()
        R.append(r)
R=pd.DataFrame(R); R.to_csv('ring.csv',index=False); print(R.round(4).to_string())
