"""step478.py -- 478 keV step in each wall end, B4C runs minus no target or 3He, 1-20 ms: free scale k (mV per MeV, one end), free resolution, free norm (= share of all slow neutrons absorbed by the disc). No use of scint_cal (not valid for these runs). -> step478.csv
MC: sb4c of role early (3e6 neutrons, 5.33e6 per pulse, all absorbed), 478 keV line 56 % -> 94 %: weight 0.94/0.56. Each end is taken as E/2 (attenuation not simulated)."""
import glob,numpy as np,pandas as pd
from scipy.optimize import minimize
D='/media/ucla/work/ntof_pass2/holistic/early/'
def load(rs):
    H={};q=0
    for r in rs:
        z=np.load(f'{D}d/e_{r}.npz'); q+=z['bunches'][:,1].sum()/7e12
        for k in z.files:
            if k.startswith('H_WAL'): H[k]=H.get(k,0)+z[k].sum(0)
    return H,q,z['TE'],z['AE']
B,qB,TE,AE=load([224450,224451,224452,224453,224454]); T,qT,_,_=load([224456,224457,224462,224464,224467]); N,qN,_,_=load([224345,224347,224349,224353]); i,j=np.searchsorted(TE,[.99,19.9])
m=pd.concat([pd.read_csv(f,header=None,names=['arm','g0','g1','g2','g3','p0','p1','E','t','vol','proc','first']) for f in glob.glob(D+'sim/sb4c_*_nsingles.csv')]); m=m[(m.t>TE[i])&(m.t<TE[j])]
rng=np.random.default_rng(1); W=5.33e6/sum(int(open(f).read().split()[0]) for f in glob.glob(D+'sim/sb4c_*_n.txt')); print('weight',W,'(before 0.94/0.56)'); W*=.94/.56
# geant arm number -> data arm
G4={3:'C',1:'B',2:'A',0:'D'}; rows=[]
for a in 'ABCD':
    num=[k for k,v in G4.items() if v==a][0]
    for g in range(4):
        e=m.loc[m.arm==num,f'g{g}'].to_numpy(); e=np.repeat(e[e>.02],3)
        z=rng.standard_normal(len(e))
        for end in(1,2):
            k0=f'H_WAL{a}{2*g+end}'; y=B[k0][i:j].sum(0)/qB; vb=B[k0][i:j].sum(0)/qB**2
            for ref,(X,q) in dict(none=(N,qN),He3=(T,qT)).items():
                d=y-X[k0][i:j].sum(0)/q; v=vb+X[k0][i:j].sum(0)/q**2
                def mod(p): k,res=np.exp(p); return np.histogram(e*k*(1+res*z/np.sqrt(np.maximum(e,.03)/.3)),AE)[0]*W/3
                def chi(p,full=0):
                    h=mod(p); s=np.exp(p[0]); u=(AE[:-1]>=s*.13)&(AE[1:]<=s*.40)
                    if u.sum()<6 or AE[0]>s*.13 or not 12<s<120 or not .03<np.exp(p[1])<.6: return (1e9 if not full else (np.nan,1e9,1))
                    w=1/(v+(.05*np.abs(d))**2+1)[u]; n=(d[u]*h[u]*w).sum()/(h[u]**2*w).sum(); c=((d-n*h)[u]**2*w).sum(); return (n,c,u.sum()) if full else c/u.sum()
                best=min((minimize(chi,[np.log(s),np.log(.12)],method='Nelder-Mead',options=dict(maxiter=120)) for s in(15,22,32,46,65,90)),key=lambda o:o.fun); n,c,u=chi(best.x,1); rows.append(dict(ch=f'{a}{g+1}.{end}',ref=ref,k=np.exp(best.x[0]),res=np.exp(best.x[1]),share=n,chi2=c,nb=u))
R=pd.DataFrame(rows); R.to_csv('step478.csv',index=False); print(R[R.ref=='none'].round(3).to_string()); print(R.groupby('ref').share.describe().round(3)); print(R.groupby([R.ch.str[0],'ref']).share.median().unstack().round(3))
from ntof_calorimetry import scint_cal as S; print(R.groupby(R.chi2.lt(1e8)).size()); print('scale over scint_cal/2:',(R[R.ref=='none'].k.to_numpy().reshape(-1,2)/(S.W.k.reindex([f'{a}{g}' for a in 'ABCD' for g in(1,2,3,4)]).to_numpy()[:,None]/2)).round(2).tolist())
