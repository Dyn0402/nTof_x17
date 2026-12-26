"""ac_mu.py -- arm-to-arm time zero from beam-on through-going tracks: A-C lines (both chambers) and D lines pointing at B.  dt = t(wall 1) - t(wall 2) in match/arms' frame (ms >= 12).
Muons: the line misses the capsule by > 60 mm, straight, steep (|dy/dz| > 0.15), both plastics fired; muons go DOWN so the higher wall fires first."""
import numpy as np,pandas as pd,csv
from scipy.optimize import minimize
from scipy.stats import norm
reg={r['tag']:(int(r['run']),r['subrun']) for r in csv.DictReader(open('/home/dylan/PycharmProjects/nTof_x17/rerun/ntof/ntof_registry.csv'))}
def two(x,fix=None):
    x=x[np.isfinite(x)]; m0=np.median(x); x=x[abs(x-m0)<12]
    def nll(v):
        c,h,s,f,b=v; f=1/(1+np.exp(f)); b=1/(1+np.exp(b))
        if not .4<s<4 or not 1<h<4: return 1e9
        return -np.log((1-b)*(f*norm.pdf(x,c-h,s)+(1-f)*norm.pdf(x,c+h,s))+b/24).sum()
    r=min((minimize(nll,(m0+a,2.2,1.1,0,3),method='Nelder-Mead',options=dict(maxiter=6000,maxfev=6000)) for a in(-2,0,2)),key=lambda r:r.fun).x; return r[0],r[1],r[2],1/(1+np.exp(r[3])),1/(1+np.exp(r[4])),len(x)
def boot(x,n=30):
    g=np.random.default_rng(0); return np.std([two(g.choice(x,len(x)))[:4] for _ in range(n)],0)
if __name__=='__main__':
    M=pd.read_parquet('../../holistic/tracks/cache/thru.parquet'); M=M[M.col&~M.cosmic&(M.ms>=8)]; M['run']=M.runA.astype(int); M['sub']=M.tag.map(lambda t:reg[t][1]); M['sl']=M.d_yA/M.d_zA; M['kink']=np.hypot(M.dax,M.day)
    d=pd.read_parquet('cache/fl_AC.parquet').rename(columns={'eventId':'ev'}); J=M.merge(d,on=['run','sub','ev']); print('lines',len(M),'with both walls',len(J)); J.to_parquet('cache/j_AC.parquet')
    P=(J.pmv0>100)&(J.pmv1>120); mu=P&(J.sA.abs()>40)&(J.kink<.06); W=J.dw
    for nm,k in (('all both-wall lines',J.run>0),('miss, both plastics large',mu)): print(nm,np.round(two(W[k].to_numpy()),2))
    for lo in (.05,.15,.25):
        u,v=J[mu&(J.sl>lo)],J[mu&(J.sl<-lo)]; print('|slope|>',lo,'A higher: n',len(u),'median %.2f'%u.dw.median(),'C higher: n',len(v),'median %.2f'%v.dw.median(),'mean of the two %.2f'%((u.dw.median()+v.dw.median())/2), 'err ~%.2f'%(np.hypot(u.dw.std()/len(u)**.5,v.dw.std()/len(v)**.5)*.63)); print(np.histogram(u.dw,np.arange(5,25))[0],np.histogram(v.dw,np.arange(5,25))[0])
