"""core4.py -- as core3.py with plastic-energy QUANTILE bins (data and simulation have the same 12B spectrum, so no energy scale enters), per bar.  Resolution from muons is a fixed input in the second fit."""
import numpy as np,pandas as pd; from core import *
rob=lambda x:(np.quantile(x,.84)-np.quantile(x,.16))/2; M=pd.read_parquet('cache/muAC.parquet'); O=[]; mp={'A':2.7,'C':2.8,'D':2.1}; RES={'A':4.9,'C':6.2}
Q=[.03,.2,.4,.6,.8,.93,.99]
for a in 'ACD':
    z=Z[Z.a=='ABCD'.index(a)].copy(); z['ib2']=((z.ke0+.511)/(z.ke0**2+2*z.ke0*.511))**2; b=np.quantile(z.ke0,np.linspace(.02,.98,9)); x,y=[],[]
    for i in range(8): q=z[z.ke0.between(b[i],b[i+1])]; x.append(q.ib2.mean()); y.append(rob(q.s)**2)
    k,w2=np.polyfit(x,y,1); d=data(a); par=[]
    for par in ('all','even runs/2','odd runs/2'):
        dd=d if par=='all' else d[(d.run//2)%2==(0 if par[0]=='e' else 1)]; S=[];s2=[];e=[]
        qd=dd.groupby('pb').P.quantile(Q).unstack(); qz=z.P.quantile(Q).to_numpy()
        for i in range(6):
            lo,hi=dd.pb.map(qd.iloc[:,i]),dd.pb.map(qd.iloc[:,i+1]); q=dd[(dd.P>=lo)&(dd.P<hi)]; zz=z[z.P.between(qz[i],qz[i+1])]; r=fit(q.s,zz.s); S.append(zz.ib2.mean()*k); s2.append(r[0]**2); e.append(2*r[0]*max(.3,r[0]*3/np.sqrt(len(q)),))
        S,s2,e=map(np.array,(S,s2,e)); A=np.c_[np.ones(6),S]; cv=np.linalg.inv((A/e[:,None]).T@(A/e[:,None])); p=cv@((A/e[:,None]).T@(s2/e)); chi=(((s2-A@p)/e)**2).sum()
        print(a,par,'sigma',np.sqrt(s2).round(1),'sim scatter',np.sqrt(S).round(1),'-> const %.0f+-%.0f mm2, scatter variance x %.2f+-%.2f chi2 %.1f/4'%(p[0],cv[0,0]**.5,1+p[1],cv[1,1]**.5,chi),end=' '); 
        if a in RES: c=RES[a]**2+mp[a]**2; f=((s2-c)*S/e**2).sum()/(S**2/e**2).sum(); print('| resolution+map fixed (%.0f): scatter x %.2f'%(c,1+f),'chi2 %.1f/5'%((((s2-c-f*S)/e)**2).sum())); O.append(dict(arm=a,half=par,const=p[0],e=cv[0,0]**.5,scat=1+p[1],es=cv[1,1]**.5,fixed=c,scat_fixed=1+f))
        else: print(); O.append(dict(arm=a,half=par,const=p[0],e=cv[0,0]**.5,scat=1+p[1],es=cv[1,1]**.5))
pd.DataFrame(O).round(2).to_csv('core4.csv',index=False)
