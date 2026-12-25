"""al28.py -- lifetime of the activity seen in the singles of windows without protons (free lifetime) and 8Li / 16N in the triggers -> al28.csv, fig_afterpulse.png"""
from lib import *; import pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
G=pd.read_csv(D+'zero_table.csv'); G=G[(G.n<=10)&G.gap.notna()&(G.tr>600)].reset_index(drop=True); H={}
for f in sorted(glob.glob(D+'z2/zero_*.npz')):
    r=int(f[-10:-4]); z=np.load(f); pt,pq=z['pk_psTime']/1e9,z['pk_PulseIntensity']; k=(pq>1e11)&(pt>0); o=np.argsort(pt[k]); H[r]=(pt[k][o],pq[k][o]/7e12,z['pk_BunchNumber'],pt)
tt=np.empty(len(G))
for r,g in G.groupby('run'): m=dict(zip(H[r][2],H[r][3])); tt[g.index]=[m[b] for b in g.b]
def idx(tau): 
    out=np.empty(len(G))
    for r,g in G.groupby('run'): lt,lq=H[r][:2]; t=tt[g.index]; d=t[:,None]-lt[None]; out[g.index]=(np.where(d>0,np.exp(-np.maximum(d,0)/tau),0)*lq).sum(1)
    return out
def fit(y,X):
    X=X*.08; b=np.r_[max(y.mean()/.08,.1),np.zeros(X.shape[1]-1)]
    for _ in range(40): mu=np.maximum(X@b,.3); C=np.linalg.inv((X/mu[:,None]).T@X); b=C@((X/mu[:,None]).T@y)
    mu=np.maximum(X@b,.3); return b,np.sqrt(np.diag(C)),2*(mu-y+np.where(y>0,y*np.log(np.maximum(y,1e-9)/mu),0)).sum(),((y-mu)**2/mu).sum()/(len(y)-len(b))
TA=np.geomspace(60,700,31); I={t:idx(t) for t in TA}; run=pd.get_dummies(G.run).values.astype(float); rows=[]
for v in('w15','w40','p50'):
    y=G[v].values.astype(float); c=np.array([fit(y,np.c_[run,I[t]])[2] for t in TA]); i=c.argmin(); p=np.polyfit(np.log(TA[max(i-3,0):i+4]),c[max(i-3,0):i+4],2); t0=np.exp(-p[1]/2/p[0]); e=t0/p[0]**.5; b,s,_,q=fit(y,np.c_[run,idx(194.5)]); rows.append(dict(rate=v,tau_s=t0,e_tau=e,amp194=b[-1],e_amp=s[-1],chi2dof=q)); print(v,f'free lifetime {t0:.0f}+-{e:.0f} s (28Al: 194.5)  amplitude at 194.5 s {b[-1]:.2f}+-{s[-1]:.2f} Hz per nominal pulse  chi2/dof {q:.2f}')
y=G.n.values.astype(float); r8=[]
for ks in(['8Li'],['8Li','16N']): b,s,_,q=fit(y,np.c_[np.ones(len(G)),G[ks].values]); print('triggers',ks,b.round(2),s.round(2),'chi2/dof %.2f'%q); r8.append((b,s))
for k,t in(('8Li',1.2117),('16N',10.29),('11Be',19.85)): b,s,_,q=fit(y,np.c_[np.ones(len(G)),G[k].values]); print(k,'triggers per nominal pulse %.1f+-%.1f'%(b[1]*t,s[1]*t))
b,s,_,q=fit(y,np.ones((len(G),1))); print('windows',len(G),'mean rate',b,s)
pd.DataFrame(rows).to_csv(D+'al28.csv',index=False)
plt.rcParams.update({'font.size':10.5}); fg,ax=plt.subplots(1,2,figsize=(10,4.2)); x=idx(194.5); q=np.unique(np.quantile(x,np.linspace(0,1,13))); y=G.w15.values/.08; m=[(x[(x>=l)&(x<=h)].mean(),y[(x>=l)&(x<=h)].mean(),(y[(x>=l)&(x<=h)].sum()/.08)**.5/((x>=l)&(x<=h)).sum()) for l,h in zip(q[:-1],q[1:])]; m=np.array(m); ax[0].errorbar(m[:,0],m[:,1],m[:,2],fmt='o',ms=4,color='#2c7fb8'); b,s,_,_=fit(G.w15.values.astype(float),np.c_[np.ones(len(G)),x]); X=np.linspace(0,m[:,0].max()*1.05,5); ax[0].plot(X,b[0]+b[1]*X,color='#c0392b',lw=1); ax[0].set(xlabel='$^{28}$Al activity index (nominal pulses, 194 s memory)',ylabel='wall singles ≥ 15 mV, 4 arms [Hz]')
ed=[0,1.3,2.5,5,10,30,200,1e9]; g=G.gap.values; n=G.n.values
for i,(l,h) in enumerate(zip(ed[:-1],ed[1:])): k=(g>=l)&(g<h); w=.08*k.sum(); ax[1].errorbar(i,n[k].sum()/w,max(n[k].sum(),1)**.5/w,fmt='o',ms=4,color='k') if k.sum() else None
ax[1].axhline(23.46,color='grey',lw=.8,label='beam-off runs'); ax[1].set_xticks(range(7)); ax[1].set_xticklabels(['1.2','2.4','3.6–5','5–10','10–30','30–200','>200']); ax[1].set(xlabel='time since the last proton pulse [s]',ylabel='triggers without protons [Hz]',ylim=(0,60)); ax[1].legend(frameon=False,fontsize=9); [a.grid(alpha=.2) for a in ax]; fg.tight_layout(); fg.savefig(D+'fig_afterpulse.png',dpi=150)
