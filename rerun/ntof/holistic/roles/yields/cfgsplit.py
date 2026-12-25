"""cfgsplit.py -- splits the gain-matched ratio (configuration / 3He production, gainmatch.csv) into a capture part R and a 12B part x: r(t) = R (1-f12(t)) + x f12(t); f12 = 12B share of production from model_fit -> cfgsplit.csv, fig_configurations.png"""
from model import *
G=pd.read_csv(D+'gainmatch.csv'); W=[(1,2),(2,4),(4,8),(8,12),(12,16),(16,20)]; M=pd.read_csv(D+'model_fit.csv').set_index('sample'); f={}
for a in range(4):
    y,e,Q,nb=hist(lambda T,a=a:T.arm==a,None,np.array([w[0] for w in W]+[20.])); t=y/Q; b_=np.array([w[0] for w in W]+[20.]); f[ARM[a]]=M.loc[ARM[a],'b12']*(np.exp(-b_[:-1]/29.14)-np.exp(-b_[1:]/29.14))/t
print({k:v.round(3).tolist() for k,v in f.items()})
rows=[]
for c,g in G.groupby('cfg',sort=False):
    for _,q in g.iterrows():
        if q.eN/q.N>.1: continue
        r=np.array([q[f'r{w[0]}'] for w in W]); e=np.hypot([q[f'e{w[0]}'] for w in W],.02*r); k=np.arange(6)>=2; X=np.stack([1-f[q.arm],f[q.arm]],1)[k]/e[k][:,None]; C=np.linalg.inv(X.T@X); p=C@(X.T@(r[k]/e[k])); rows.append(dict(cfg=c,arm=q.arm,R_capture=p[0],eR=C[0,0]**.5,x_12B=p[1],ex=C[1,1]**.5,chi2=((X@p-r[k]/e[k])**2).sum()))
R=pd.DataFrame(rows); print(R.round(3).to_string()); T=[]
for c,g in R.groupby('cfg',sort=False):
    o=dict(cfg=c)
    for v,e in(('R_capture','eR'),('x_12B','ex')): w=1/(g[e]**2); m_=(g[v]*w).sum()/w.sum(); o[v]=m_; o[e]=max(w.sum()**-.5,g[v].std()/len(g)**.5 if len(g)>1 else 0)
    T.append(o)
T=pd.DataFrame(T); T.to_csv(D+'cfgsplit.csv',index=False); print(T.round(3).to_string())
plt.rcParams.update({'font.size':10.5}); fg,ax=plt.subplots(figsize=(8.4,4.8)); xx=np.arange(len(T)); ax.bar(xx-.18,T.R_capture,.34,yerr=T.eR,color='#f2c08a',ecolor='#a55',label='captures (4–20 ms)'); ax.bar(xx+.18,T.x_12B,.34,yerr=T.ex,color='#9ecae1',ecolor='#246',label='29 ms part ($^{12}$B)'); C_=.14/.66
exp={'no target':(None,.14),'B4C':(None,.154+.846*C_)}; 
for i,c in enumerate(T.cfg):
    if c in exp: ax.plot([i+.02,i+.35],[exp[c][1]]*2,color='k',lw=2,label='expected $^{12}$B (no target: 14 % born in the counters, role calo;\nB4C: the no-target value plus the carbon mass)' if c=='no target' else None)
ax.axhline(1,color='grey',lw=.7); ax.set_xticks(xx); ax.set_xticklabels(['none','Marex','B$_4$C','$^3$He\n15–16 Jul','$^3$He + Pb\n16 Jul','$^3$He + Pb\n17 Jul','$^3$He\n17–21 Jul'],fontsize=9); ax.set_ylabel('rate per proton / $^3$He production'); ax.set_ylim(0,1.35); ax.legend(frameon=False,fontsize=9,loc='upper left'); fg.savefig(D+'fig_configurations.png',dpi=150,bbox_inches='tight')
