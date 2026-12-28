"""specfit.py -- mV per MeV of every bar and period from lines only: 2.223 MeV gamma (escale's own simulation, from scintillators) + a free smooth hard tail exp; window 1.1-2.8 MeV. Also the 478 keV step (B4C). Resolution free. -> gains_c.csv"""
import sys,numpy as np,pandas as pd; sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic2/escale'); from ll import *; from scipy.optimize import minimize
P=pd.read_csv(H+'tables/plastic.csv').set_index('bar'); hy=np.concatenate([bars(sim(q)[0],emin=.3) for q in('h_plas','h_liq','h_board','h_near')]); bc=bars(sim('b_cap')[0],emin=.05); rng=np.random.default_rng(1); LH=np.maximum(light(hy),1e-3); LB=np.maximum(light(bc),1e-3)
if len(LH)>150000: LH=rng.choice(LH,150000,replace=False)
if len(LB)>100000: LB=rng.choice(LB,100000,replace=False)
KK=dict(prod=[1]*8,none=[.41,.61,.18,.354,.445,.255,.335,.17],B4C=[.99,1.01,.36,.74,1.,.555,.73,.29]); KK['3He']=KK['B4C']; print(len(LH),len(LB)); zH=rng.normal(size=(2,len(LH))); zB=rng.normal(size=(2,len(LB))); rows=[]
def dat(z,b,t0=1.0079,t1=20.2):
    TE,AE=z['TE'],z['AE']; i,j,l,m=np.searchsorted(TE,[t0,t1,32,79]); h=z['H_'+b]; return AE,h[i:j].sum(0),h[l:m].sum(0),z['Q_'+b[0]]
pk={}
def peak(AE,y):
    n=(len(y)-1)//5*5; h=y[1:n+1].reshape(-1,5).sum(1); A=np.sqrt(AE[1:n+1:5]*AE[6:n+7:5]); g=np.convolve(np.log(h+1),[.25,.5,.25],'same'); m=np.flatnonzero((g[1:-1]>=g[:-2])&(g[1:-1]>g[2:])&(A[1:-1]>14))+1; return A[m],h[m]
REF={}
for r,nm in((224570,'prod'),(224457,'3He'),(224450,'B4C'),(224345,'none')) if 0 else ((224345,'none'),(224450,'B4C'),(224457,'3He'),(224570,'prod')):
    if not os.path.exists(f'r_{r}.npz'): continue
    z=np.load(f'r_{r}.npz')
    for b in BARS:
        AE,y,l,Q=dat(z,b); k0,c=P.k[b],P.c[b]*KK[nm][BARS.index(b)]
        def fit(L,zz,lo,hi,starts,extra,rlo=.15,rhi=.34,kk=None):
            best=(1e99,)
            for s in starts:
                def f(p):
                    k,res=p
                    if not(.1*k0<k<1.6*k0 and .78*kk<k/k0<1.28*kk and rlo<=res<rhi): return 1e99
                    A=AE/k0; u,v=np.searchsorted(AE,[mv(lo,k,c),mv(hi,k,c)]); 
                    if u<2 or v-u<8: return 1e99
                    T=[hist(mv(smear(L,q,res,0),k,c),AE[u:v+1],2) for q in zz]; T=T[0]+T[1]; e=.5*(AE[u:v]+AE[u+1:v+1])/k; w=np.diff(AE[u:v+1]); X=[T]+[w*np.exp(-e/t) for t in extra]; d=y[u:v]; co,c2=nnls2(d,d+(.015*d)**2+1,X); f.n=v-u-len(X)-2; f.co=co*np.array([x.sum() for x in X])/d.sum(); return c2/f.n
                q=minimize(f,[k0*s,.2],method='Nelder-Mead',options=dict(xatol=.05,fatol=.003,initial_simplex=[[k0*s,.2],[k0*s*1.08,.2],[k0*s,.28]]))
                if q.fun<best[0]: f(q.x); best=(q.fun,q.x[0],q.x[1],f.co[0])
            return best
        kk=KK[nm][BARS.index(b)]; a=fit(LH,zH,1.1,3.,(.85*kk,kk,1.15*kk),(.7,3.),kk=kk); d=dict(per=nm,bar=b,H=a[1]/k0,Hc=a[0],Hr=a[2],Hf=a[3])
        if nm=='B4C' and b!='D2': q=fit(LB,zB,.2,.42,(.85*kk,kk,1.15*kk),(.15,1.),kk=kk); d.update(B=q[1]/k0,Bc=q[0],Br=q[2],Bf=q[3])
        rows.append(d); print({k:(round(float(v),3) if not isinstance(v,str) else v) for k,v in d.items()},flush=True)
pd.DataFrame(rows).to_csv('gains_c.csv',index=False)
