"""gaintail.py -- tail (8-9)/(6-7) MeV and (7-9)/(5-7) at 1-11 ms against the pulse height at 5 MeV: compression at fixed mV or physics? -> gaintail.csv, fig_gaintail.png"""
from lib import *; import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; from scipy.stats import spearmanr
plt.rcParams.update({'font.size':10.5,'axes.spines.top':False,'axes.spines.right':False}); R=[]
for p in('none','B4C','3He'):
    d,v=cube(p,[1.0079,11.],[5,6,7,8,9],sub=False); d=d[:,0]; v=v[:,0]
    for i,b in enumerate(BARS): a,c=d[i,2:].sum(),d[i,:2].sum(); R.append(dict(per=p,bar=b,mV5=mv(np.array([5.]),GN[p,b]*P.k[b],P.c[b]*GN[p,b])[0],tail=a/c,err=a/c*np.sqrt(v[i,2:].sum()/a**2+v[i,:2].sum()/c**2)))
R=pd.DataFrame(R); R.to_csv('gaintail.csv',index=False); print(R.pivot(index='bar',columns='per',values=['mV5','tail']).round(3).to_string()); print(spearmanr(R.mV5,R['tail']))
g=[]
for s in('none','3He'):
    b=bars(loadmc(s)); k=(b[:,1]>1.0079)&(b[:,1]<11); g.append(b[k&(b[:,0]>7)&(b[:,0]<9),2].sum()/b[k&(b[:,0]>5)&(b[:,0]<7),2].sum())
print('G4 tail, table width',g)
fg,ax=plt.subplots(figsize=(6.6,4.3))
for p,c,m,l in(('none','#6b7280','o','no target'),('B4C','#1baf7a','s','B₄C'),('3He','#d1495b','D','³He capsule')): q=R[R.per==p]; ax.errorbar(q.mV5,q['tail'],q.err,fmt=m,color=c,ms=5,label=l); [ax.annotate(b,(x,y),xytext=(5,3),textcoords='offset points',fontsize=8,color=c) for b,x,y in zip(q.bar,q.mV5,q['tail'])]
ax.set(yscale='log',xlabel='pulse height of 5 MeV [mV]',ylabel='pulses 7–9 MeV / pulses 5–7 MeV'); ax.legend(frameon=False); fg.tight_layout(); fg.savefig('fig_gaintail.png',dpi=150)
