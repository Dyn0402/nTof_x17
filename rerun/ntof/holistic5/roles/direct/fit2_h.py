"""fit2.py -- spectrum x time, 1-7 MeV in .5 MeV steps, 9 time bins. Factors on direct hydrogen (Ph), direct others (Pn), wandered hydrogen (Wh), wandered others (Wn), edge L; gain, bend, width nuisances. Extra photons with Geant4's mixture or iron's spectrum. -> fit2.csv"""
import numpy as np,pandas as pd,sys,os
from scipy.optimize import least_squares; from scipy.special import erf
Z=np.load('cube2_BD.npz'); T,EB,mon=Z['T'],Z['EB'],Z['mon']; c=(EB[1:]+EB[:-1])/2; here=os.getcwd(); os.chdir('/media/ucla/work/ntof_pass2/holistic4/photons'); sys.path.insert(0,'.'); import elfit as F; os.chdir(here)
PER=('none','B4C','3He'); FE=F.tmpl('Fe')[:32]; CU=F.tmpl('Cu')[:32]; CL=F.tmpl('Cl')[:32]
sg=np.mean([np.sqrt(a*a*c+(b*c)**2) for a,b in F.AB],0); ex=sg*np.sqrt(1.15**2-1); W=np.diff(.5*(1+erf((EB[None]-c[:,None])/ex[:,None]/2**.5)),axis=1); W/=W.sum(1)[:,None]
NB=24; reb=lambda x:x[...,:NB].reshape(x.shape[0],-1,2).sum(-1)
def run(p,edge='lead',src='mix',shape=1,q=slice(3,9),mode='free',lo=0,sys_=.03,fix=None):
    e=Z[edge if edge=='E_nopb' else('E_3He' if p=='3He' else 'E_none')]; G=Z['G_'+p]; D,V,S=Z['D_'+p],Z['V_'+p],Z['S_'+p]; f=(mon if shape else np.ones(9))[:,None]
    def mod(x):
        Ph,Pn,Wh,Wn,L=x[:5]; g,b,w=x[5:8]; H,N=G[0,0],G[1,0]
        if src=='mix': m=Pn*N[0]+Wn*N[1]; v=0
        else:
            t=dict(Fe=FE,Cu=CU,Cl=CL)[src]; t=t/t[8:24].sum(); X=np.outer((Pn-1)*N[0][:,8:24].sum(1)+(Wn-1)*N[1][:,8:24].sum(1),t); m=N[0]+N[1]+X; v=0
        m=(m+Ph*H[0]+Wh*H[1])*f+L*e[0]; v=(1.5**2*G[0,1,0]+.6**2*G[0,1,1]+3.**2*G[1,1,0]+1.2**2*G[1,1,1])*f**2+e[1]; m=m+w*(m@W-m); d=D+S*(.025*g+.015*b*(c-3)/5); return d,m,v
    def res(y):
        x=ex_(y); d,m,v=mod(x); r=((reb(d)-reb(m))/np.sqrt(reb(V+v)+(sys_*reb(D))**2))[q]; return np.r_[r[:,lo:].ravel(),x[5:8],(x[4]-1)/.15]
    fix=fix or {}; free=[i for i in range(8) if i not in fix and not(mode=='A' and i==2+99)]
    def ex_(y): x=np.array([1.,1.5,.6,.6,1,0,0,0]); [x.__setitem__(i,v) for i,v in fix.items()]; x[free]=y; return x
    r=least_squares(res,ex_(np.zeros(len(free)))[free]*0+np.array([1.,1.5,.6,.6,1,0,0,0])[free],diff_step=1e-3); C=np.linalg.pinv(r.jac.T@r.jac); x=ex_(r.x); s=np.zeros(8); s[free]=np.sqrt(np.diag(C)); return x,s,2*r.cost,len(r.fun)-len(free)-4,mod(x)
if __name__=='__main__':
    R=[]
    for edge in('lead','E_nopb'):
        for src in('mix','Fe','Cu','Cl'):
            for q,qn in((slice(3,9),'3.6-20'),(slice(0,9),'1-20')):
                for p in PER:
                    x,s,ch,n,_=run(p,edge,src,q=q); PA=dict(none=1.66,B4C=2.33,**{'3He':1.51})[p]; y=run(p,edge,src,q=q,fix={0:PA})[2]-ch
                    R.append(dict(edge=edge,src=src,bins=qn,per=p,chi2=ch,ndf=n,**{a:f'{x[i]:.2f}+-{s[i]*max(1,(ch/n)**.5):.2f}' for i,a in enumerate(('Ph','Pn','Wh','Wn','L'))},g=x[5]*2.5,bend=x[6],w=x[7],dchi_formA=y))
    R=pd.DataFrame(R); R.to_csv('fit2.csv',index=False); pd.set_option('display.width',250); print(R.round(2).to_string())
