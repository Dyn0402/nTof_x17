"""extra.py -- other lifetimes inside the 80 ms window. (a) all triggers >= 35 ms: 12B (29.14) + X(tau) + cosmics; (b) plastic >= 8.5 MeV from 5 ms (no captures there), parasitic and dedicated -> extra.csv"""
from tau import *; import pandas as pd
EM=np.array([3.03,2.1,2.28,2.5]); X={'12N':11.0/np.log(2),'13B':17.33/np.log(2),'9C':126.5/np.log(2),'9Li':178.3/np.log(2),'8B':770/np.log(2),'8Li':839.9/np.log(2)}
offs=[r for r in(224678,224680,224681,224682,224683,224684,224686,224687,224610,224608,224609,224611,224612,224613) if os.path.exists(f'{D}trg/{r}.npz')]; Z=[np.load(f'{D}trg/{r}.npz') for r in offs]; WL=sum(len(z['b']) for z in Z)*.08
def cosr(cut): return sum((z['T']['p']/PT[z['T']['a'].astype(int)]*EM[z['T']['a'].astype(int)]>=cut).sum() for z in Z)/WL
rows=[]
print('beam-off windows live s',round(WL),'rate',cosr(0),'above 8.5 MeV',cosr(8.5))
def go(lab,cut,t0,taux,bk):
    b=np.arange(t0,79.1,1.); sel=lambda T:T.pe*EM[T.arm.values]>=cut; y,e,Q,nb=hist(sel,None,b,bk); g=lambda t:np.exp(-b[:-1]/t)-np.exp(-b[1:]/t); c=cosr(cut)*nb*np.diff(b)*1e-3
    if t0>=30:
        d=.115; y8=hist(lambda T:np.ones(len(T),bool),None,np.array([8.,12.]),bk)[0][0]*.72; c=c+y8*shape(b/(1+d),0.)/shape(np.r_[8.,12.]/(1+d),0.)[0]
    A=np.stack([g(29.142),g(taux)],1)*Q; x=np.array([max(y.sum()/Q*2,1e-3),0.])
    for _ in range(60): mu=np.maximum(A@x+c,1e-3); C=np.linalg.inv((A/mu[:,None]).T@A); x=C@((A/mu[:,None]).T@(y-c))
    return x,np.sqrt(np.diag(C)),((y-A@x-c)**2/np.maximum(A@x+c,1)).sum(),len(y)-2
for n,t in X.items():
    for lab,cut,t0,bk in(('all E, >=35 ms',0,35,None),('>8.5 MeV, >=5 ms, parasitic',8.5,5,lambda B:B.q<=.86),('>8.5 MeV, >=5 ms, dedicated',8.5,5,lambda B:B.q>.86),('>8.5 MeV, >=12 ms',8.5,12,None)):
        x,s,c2,nd=go(lab,cut,t0,t,bk); rows.append(dict(nuclide=n,tau_ms=t,sample=lab,b12=x[0],e_b12=s[0],X=x[1],eX=s[1],UL95=max(x[1],0)+1.64*s[1],chi2=c2,ndf=nd))
R=pd.DataFrame(rows); R.to_csv(D+'extra.csv',index=False); print(R.round(3).to_string())
