"""tail.py -- claim 5: tail (7-9)/(5-7 MeV) of each bar with the SAME 3He target and the same ms in run 224457 (early) and in production 224570, and against time -> tail.csv"""
import sys,os; sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic4/hard'); os.chdir('/media/ucla/work/ntof_pass2/holistic4/hard')
from lib import *; O=[]; Tm=np.array([1.0079,3,5,7,9,11,14,19.95])
Z={r:np.load(H3+f'ref3/room2/r_{r}.npz') for r in(224345,224347,224353,224450,224452,224457,224570)}
def spec(r,b,a,c,Ed,p):
    z=Z[r]; u,w=np.searchsorted(z['TE'],[a,c]); m=mv(np.asarray(Ed,float),GN[p,b]*P.k[b],P.c[b]*GN[p,b]); return np.diff(np.interp(m,z['AE'],np.r_[0,np.cumsum(z['H_'+b][u:w].sum(0))]))/float(z['Q_'+b[0]])
for p,rs in dict(none=(224345,224347,224353),B4C=(224450,224452),**{'3He':(224457,),'prod':(224570,)}).items():
    for b in BARS:
        for r in rs:
            for a,c in [(1.0079,11.)]+list(zip(Tm[:-1],Tm[1:])):
                s=spec(r,b,a,c,[5,7,9],p); l=spec(224570,b,32.,79.,[5,7,9],'prod')*F[p]*ex(a,c)/ex(32.,79.); n=(s-l); q=float(Z[r]['Q_'+b[0]]); O.append(dict(per=p,run=r,bar=b,a=a,c=c,tail=n[1]/n[0],err=n[1]/n[0]*np.sqrt(s[1]/n[1]**2+s[0]/n[0]**2)/q**.5,mV5=mv(np.array([5.]),GN[p,b]*P.k[b],P.c[b]*GN[p,b])[0]))
O=pd.DataFrame(O); O.to_csv('/media/ucla/work/ntof_pass2/holistic4/ref4b/tail.csv',index=False); q=O[(O.a<1.1)&(O.c>10)]; print(q.pivot_table(index='bar',columns='run',values='tail').round(3).to_string()); print(q.pivot_table(index='bar',columns='per',values='mV5').round(0).to_string()); print(q.pivot_table(index='bar',columns='run',values='err').round(3).to_string())
for p in('none','B4C','3He','prod'): print(p); print(O[(O.per==p)&(O.c-O.a<9)].pivot_table(index='bar',columns='a',values='tail').round(3).to_string())
from scipy.stats import spearmanr
for p in('none','B4C','3He','prod'): z=q[q.per==p].groupby('bar')[['mV5','tail']].mean(); print(p,'rank correlation tail/mV within target',spearmanr(z.mV5,z['tail']))
