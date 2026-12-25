import numpy as np,pandas as pd,matplotlib.pyplot as plt
from scipy.optimize import curve_fit
import json
nb=259344
T={a:pd.read_parquet(f'cache/far_{a}.parquet',columns=['tag','ev','ms','s','cosmic']) for a in 'AC'}; e=np.array([25,30,35,40,45,50,55,60,65,70,74.]); w=np.diff(e); x=(e[:-1]+w/2); f=lambda t,a,tau:a*np.exp(-t/tau)
for a in 'AC':
    q=T[a]; q=q[~q.cosmic]
    for n,k,rc in (('capsule |s|<30',q.s.abs()<30,.09),('far |s|>60',q.s.abs()>60,{'A':.7183*.6877,'C':.6194*.6841}[a])):
        h=np.histogram(q.ms[k],e)[0]; r=(h-rc*nb*w*1e-3)/w; er=np.sqrt(h+(.05*rc*nb*w*1e-3)**2)/w; p,cv=curve_fit(f,x,r,p0=(r[0]*3,29),sigma=er); print(a,n,'tau %.2f +- %.2f chi2 %.1f/8'%(p[1],cv[1,1]**.5,(((r-f(x,*p))/er)**2).sum()))
S=pd.read_parquet('../dedx/trkscint.parquet',columns=['tag','event_id','arm','ms','Epl','n_trk','cosmic','tanx','x_local']).rename(columns={'event_id':'ev'}); S=S[S.ms>=2500]
J=pd.read_parquet('cache/thru6.parquet',columns=['tag','ev','far','paA','paC','k','ms']); J=J[J.ms>=25]
b=[3.2,4,5,6,7,8,10,14,30]; f2,ax=plt.subplots(figsize=(7,4.6))
for a,o in (('A','C'),('C','A')):
    s=S[(S.arm==a)&(S.Epl>3.2)]; near=s[abs(s.x_local-s.tanx*239.6-np.median(s.x_local-s.tanx*239.6))<30]; ex=J[J.far&~(J['pa'+o]>1000)][['tag','ev']].merge(s,on=['tag','ev'])
    hn=np.histogram(near.Epl,b)[0]/len(near); he=np.histogram(ex.Epl,b)[0]; print(a,'exit-arm plastic MeV',b,'\n capsule',hn.round(4),'\n through',(he/len(ex)).round(4),'n',len(ex),' >7.7:',(ex.Epl>7.7).mean().round(4),(near.Epl>7.7).mean().round(4))
M=pd.read_parquet('cache/thru.parquet'); M=M[M.col]; f3,ax=plt.subplots(2,2,figsize=(10,8)); 
for i,(z,t) in enumerate(((-330,'plane of wall C'),(330,'plane of wall A'))):
    k=(z-M.p0_zA)/M.d_zA; X=M.p0_xA+k*M.d_xA; Y=M.p0_yA+k*M.d_yA; be=~M.cosmic&(M.ms>=20)
    for j,(m,n) in enumerate(((be,'beam >= 20 ms'),(M.cosmic,'beam off'))): h=ax[i,j].hist2d(X[m],Y[m],bins=[np.arange(-250,251,25)]*2); f3.colorbar(h[3],ax=ax[i,j]); ax[i,j].set_title(f'{n}, {t}'); ax[i,j].set_xlabel('global x [mm]'); ax[i,j].set_ylabel('global y [mm]')
f3.tight_layout(); f3.savefig('fig_thru_planes.png',dpi=70)
r=M[~M.cosmic&(M.ms>=25)].groupby('run').size(); n=T['A'][~T['A'].cosmic&(T['A'].ms>=25)&(T['A'].s.abs()<30)].groupby('run').size(); q=(r/n).dropna(); q=q[n>5000]; print('through/capsule tracks per run',q.round(4).to_dict(),'chi2',(((r-n*r.sum()/n.sum())**2/r)[q.index]).sum(),len(q))
