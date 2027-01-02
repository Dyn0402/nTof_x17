"""comp.py -- late plastic pulses of production as 12B atoms: capsule (free) + outside classes in the mixture floor field + scattered (halo_cls.csv), by carbon mass, plastic only, and with extra classes. 5 % error per band on the model. Decays per 7e12 p. -> comp.csv"""
from lib11 import *; from scipy.optimize import nnls,minimize
D,Q,nb,_=load(SETS['prod']); C,Lc=cosm(); EB=[3,4,5,6,7,8,9,10,11,12,13]; f=nb*.037/Lc; L=D[(D.t>42)&(D.t<79)]; fr=ex(42,79); GOOD=list(range(8))
def spec(d,w,wt=None): m=((d.gE>WT)==bool(w)); return np.histogram(d.E[m],EB,weights=None if wt is None else d.w[m])[0].astype(float)
Y=np.r_[[spec(L,w)-f*spec(C,w) for w in(0,1)]]/Q/fr; V=np.r_[[spec(L,w)+f*f*spec(C,w)+1 for w in(0,1)]]/(Q*fr)**2
S={}
for c in TG: d,N=sim(c); S[c]=np.r_[[spec(d,w,1) for w in(0,1)]]/N
H=pd.read_csv('halo_cls.csv').set_index('cls'); MIX={'floor+scattered TALYS':(H.floor_talys+H.scattered).to_dict(),'floor+scattered TENDL':(H.floor_tendl+H.scattered).to_dict(),'scattered only':H.scattered.to_dict(),'carbon mass':CARB,'plastic only':dict(plastic=100.)}
R=[]; y=Y.ravel()
def fit(M,bounds0=None):
    m=y.copy()
    for _ in range(6): s=np.sqrt(V.ravel()+(.05*m)**2); p,_r=nnls(M/s[:,None],y/s); m=M@p
    A=M/s[:,None]; cov=np.linalg.inv(A.T@A); return p,cov,(((y-m)/s)**2).sum(),m
for n,mx in MIX.items():
    X=sum(v*S[c] for c,v in mx.items()).ravel(); M=np.c_[S['caps'].ravel(),X]; p,cov,chi,m=fit(M); k39=np.r_[[1]*6+[0]*4]; n0=(m.reshape(2,-1)*k39).sum(1); o=(p[1]*X).reshape(2,-1)
    R.append(dict(mix=n,caps=p[0],e_caps=cov[0,0]**.5,scale=p[1],e_scale=cov[1,1]**.5,**{c:p[1]*v for c,v in mx.items()},chi2=chi,ndf=len(y)-2,outside_share_3_9=(o*k39).sum()/n0.sum(),P_model=n0[1]/n0.sum())); R[-1]['m']=m
T=pd.DataFrame(R); pd.set_option('display.width',220); print(T.drop(columns='m').round(3).to_string()); T.drop(columns='m').to_csv('comp.csv',index=False)
print('data no wall',Y[0].round(3),'\n +-',np.sqrt(V[0]).round(3)); 
for n in(0,3,4): print(T.mix[n],'data/model no wall',(Y[0]/R[n]['m'][:10]).round(2),'with',(Y[1]/R[n]['m'][10:]).round(2))
print('tot 3-9 no wall %.2f with %.2f'%(Y[0][:6].sum(),Y[1][:6].sum()),'P',Y[1][:6].sum()/Y[:,:6].sum())
# prediction without any fit
p0=700*S['caps']+sum(v*S[c] for c,v in MIX['floor+scattered TALYS'].items()); print('no fit, capsule 700 + predicted: no wall %.1f with %.1f'%(p0[0][:6].sum(),p0[1][:6].sum()))
# per bar: no-wall 12B part and prediction by bar
for bnd in((3,5),(5,8),(8,13),(3,9)):
    a=[];b=[];e=[]
    for k in range(8): s=lambda d:((d.bar==k)&(d.gE<=WT)&(d.E>bnd[0])&(d.E<bnd[1])); n=s(L).sum(); a.append((n-f*s(C).sum())/Q/fr); e.append(n**.5/Q/fr)
    a,e=np.array(a),np.array(e); print('bars',BARS,bnd,(a/a.mean()).round(3),'+-',(e/a.mean()).round(3))
d,N=sim('plastic'); print('sim plastic born, by bar',[(d.w[(d.bar==k)&(d.gE<=WT)&(d.E>3)&(d.E<9)].sum()/N*8/.398).round(3) for k in range(8)])
