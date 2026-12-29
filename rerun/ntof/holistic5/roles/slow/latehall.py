"""latehall.py -- independent test of the hall part: the 1-2.5 MeV capture spectrum at 20-50 ms, where Geant4 is mostly wandered neutrons. Data: r_*.npz, tube law; 12B (T1/2 20.45 ms, late efficiency flat) and a constant part taken bin by bin in energy from 50-79 ms (the record ends at 79.4 ms). Only the production runs (3He) record after 20.3 ms. -> latehall.csv"""
from wfit import *
from scipy.optimize import nnls
m=mnew(); EB=np.arange(1,8.01,.25); TW=np.array([20,22,25,30,40,50,100.]); tau=20.45/np.log(2); BGW=[(50,57.5),(57.5,68),(68,79.4)]
def spec(p,b,t0,t1,qual='H_'):
    D=np.zeros(len(EB)-1); V=D.copy(); Q=0
    for r in RUN[p]:
        z=np.load(H3+f'ref3/room2/r_{r}.npz'); TE,AE=z['TE'],z['AE']; i,j=np.argmin(abs(TE-t0)),np.argmin(abs(TE-t1)); s=z[qual+b][i:j].sum(0); D+=np.diff(np.interp(m(EB,b,p),AE,np.r_[0,np.cumsum(s)])); Q+=float(z['Q_'+b[0]]); tt=(TE[i],TE[j])
    return D/Q,D/Q**2,tt
R=[]
for p in('3He',):
    for arms in('ABCD','AC','BD'):
        BB=[b for b in BARS if b[0] in arms]; L=[]
        for a in BGW:
            S=[spec('prod',b,*a) for b in BB]; tt=S[0][2]; L.append((sum(s[0] for s in S),sum(s[1] for s in S),tau*(np.exp(-tt[0]/tau)-np.exp(-tt[1]/tau)),tt[1]-tt[0]))
        A=np.array([[l[2],l[3]] for l in L]); B=np.array([l[0] for l in L]); VB=np.array([np.maximum(l[1],1e-12) for l in L]); par=[];cov=[]
        for e in range(B.shape[1]): W_=1/VB[:,e]; C=np.linalg.inv((A.T*W_)@A); par.append(C@(A.T@(W_*B[:,e]))); cov.append(C)
        par,cov=np.array(par),np.array(cov)
        x=X[p]; dl=x['ms']-72.2985*19.5/np.sqrt(x['E0'])*1e-3; y=X['E_3He' if p=='3He' else 'E_none']
        for t0,t1 in((20,25),(25,30),(30,40),(22,40)):
            S=[spec('prod',b,t0,t1) for b in BB]; tt=S[0][2]; a=np.array([tau*(np.exp(-tt[0]/tau)-np.exp(-tt[1]/tau)),tt[1]-tt[0]]); d=sum(s[0] for s in S)-par@a; v=sum(s[1] for s in S)+np.einsum('i,eij,j->e',a,cov,a); tot=sum(s[0] for s in S)
            def g(x,k):
                o=np.zeros((2,len(EB)-1)); rng=np.random.default_rng(1)
                for b in BB:
                    q=np.flatnonzero(k&(x['arm']=='DBAC'.index(b[0]))&(x['p'][:,int(b[1])-1]>1e-3)&(x['ms']>tt[0])&(x['ms']<tt[1])); e=x['p'][q,int(b[1])-1]; w=x['w'][q]*np.where(x['kind'][q]==1,LU[x['Z'][q],np.minimum((e*2).astype(int),23)],1.)
                    for _ in range(20): s=smear(e,rng.normal(size=len(e)),*RP.ab(b)); o[0]+=np.histogram(s,EB,weights=w)[0]/20; o[1]+=np.histogram(s,EB,weights=w*w)[0]/20
                return o
            pr,wa,ed=g(x,dl<1),g(x,dl>=1),g(y,np.ones(len(y['ms']),bool))
            for n,(i,j) in dict(soft=(0,3),step=(3,6),low=(0,6),up=(6,10),hard=(8,24)).items(): R.append(dict(per=p,arms=arms,t0=tt[0],t1=tt[1],win=n,total=tot[i:j].sum(),data=d[i:j].sum(),e=v[i:j].sum()**.5,prompt=pr[0,i:j].sum(),wand=wa[0,i:j].sum(),eg=(pr[1]+wa[1])[i:j].sum()**.5,edge=ed[0,i:j].sum()))
R=pd.DataFrame(R); R['G4all']=R.prompt+R.wand+R.edge; R['ratio']=R.data/R.G4all; R['W']=(R.data-R.edge-1.4*R.prompt)/R.wand; R['eW']=np.hypot(R.e,R.W.clip(0,1)*R.eg)/R.wand; R.to_csv('latehall.csv',index=False); print(R[(R.arms=='ABCD')|((R.win=='low')&(R.t0<21))].round(2).to_string())
