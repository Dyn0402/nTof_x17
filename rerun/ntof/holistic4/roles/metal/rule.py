"""rule.py -- the decision rule of the board, applied as written; mass needed; time and target tests with the posts. -> rule.csv"""
import numpy as np, pandas as pd
F=pd.read_csv('final.csv'); T=pd.read_csv('final_time.csv'); M=pd.read_csv('../hard/missing.csv'); print(M.columns.tolist())
S1=['vacuum chamber, window flange as steel','upper pipe as steel','column plates and bases as steel','screws, PMT shields 20 kg','all cables x 2','electronics x 2','rack, stand, lift gear x 2']
ED={'edge with lead':(75,168,589),'edge without lead (ref4b)':(110,203,610),'no edge':(138,231,648)}; P=['none','B4C','3He']; eM={}   # relative error of the missing pulses, from the three bars of missing.csv
SY=np.array([.17,.17,0])   # photon efficiency was simulated with 3He only; posts with and without target differ by 17 %
for p in P:
    m=M[M.per==p]; eM[p]=np.sqrt((m.e_data**2+m.e_g4**2).sum())/m.missing.sum(); print(p,'missing in A1 A2 B2',round(m.missing.sum(),1),'relative error',round(eM[p],3))
R=[]
g=[F[(F.per==p)&F.part.isin(S1)].gain.sum() for p in P]; e=[(F[(F.per==p)&F.part.isin(S1)].e_gain**2).sum()**.5 for p in P]
po=[F[(F.per==p)&(F.part=='steel posts 130 kg')].iloc[0] for p in P]
al=[F[(F.per==p)&F.not_contradicted] for p in P]
for k,v in ED.items():
    for i,p in enumerate(P):
        f=lambda a,ea:(a/v[i],np.hypot(ea/v[i],a/v[i]*eM[p])); s,es=f(g[i],e[i]); a,ea=f(al[i].gain.sum(),(al[i].e_gain**2).sum()**.5)
        R.append(dict(edge=k,per=p,S1=g[i],S1_share=s,e=es,below_third_sigma=(1/3-s)/es,allowed=al[i].gain.sum(),allowed_share=a,e_all=ea,below_third_sigma_all=(1/3-a)/ea,kg_posts_needed=130*v[i]/po[i].gain))
R=pd.DataFrame(R); R.to_csv('rule.csv',index=False); print(R.round(2).to_string())
for k,v in ED.items():
    for i in(0,1):
        r=po[i].gain/po[2].gain; er=r*np.hypot(SY[i],np.hypot(po[i].e_gain/po[i].gain,po[2].e_gain/po[2].gain)); m=v[i]/v[2]; em=m*np.hypot(eM[P[i]],eM['3He']); print(k,P[i]+'/3He posts',round(r,3),'+-',round(er,3),'missing',round(m,3),'+-',round(em,3),'sigma',round((r-m)/np.hypot(er,em),1))
for part in T.part.unique():
    for sel,q in (('all bins',slice(0,9)),('from 1.6 ms',slice(1,9)),('1.6-14 ms',slice(1,8)),('from 3.6 ms',slice(3,9))):
        o=[]
        for p in P:
            m=M[M.per==p].iloc[q]; t=T[(T.per==p)&(T.part==part)].iloc[q]; y=m.missing.values; ey=np.hypot(m.e_data,m.e_g4).values; x=t.frac.values; ex=t.e.values; s=(x*y/ey**2).sum()/(x*x/ey**2).sum(); er=np.sqrt(ey**2+(s*ex)**2+(.1*s*x)**2); s=(x*y/er**2).sum()/(x*x/er**2).sum(); o.append(f"{p} {((y-s*x)**2/er**2).sum():.1f}/{len(y)-1}")
        print(part[:22],sel,'chi2 (10 % shape error added):',o)
    print(T[T.part==part].pivot(index='per',columns='t0',values='frac').round(3).to_string())
