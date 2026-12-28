"""pwall_data.py -- P(wall | plastic 3-9 MeV) of the part of the plastic pulses that decays with the 12B half-life. Plastic pulses of role second (wall/wds.parquet). Rates with and without a wall pulse are fitted against time with 12B + constant + early tail. -> pwall_data.csv"""
import numpy as np,pandas as pd; from scipy.optimize import curve_fit
S='/media/ucla/work/ntof_pass2/holistic3/second/wall/'; O='/media/ucla/work/ntof_pass2/holistic3/xs/nosheet/'; T=29.14
C=pd.read_parquet('/media/ucla/work/ntof_pass2/holistic2/escale/red/cosm.parquet'); from ntof_calorimetry import scint_cal as SC; w0=(C[['s0','s1','s2','s3']].max(axis=1)<=0); print('beam-off sample: events without any wall signal',w0.sum(),'of',len(C))
b=pd.concat([pd.read_csv(S+f'wd_b{i}.csv') for i in(0,1)]).nb.sum(); D=pd.read_parquet(S+'wds.parquet',columns=['arm','t','E','Eo','hit','acc'],filters=[('t','>=',20)]); D=D[(D.E>=D.Eo)]; R=[]
for lo,hi in((3,9),(3,4.4),(4.4,9),(5,9)):
    q=D[(D.E>=lo)&(D.E<hi)]
    for arm in(0,1,2,3,-1):
        x=q if arm<0 else q[q.arm==arm]
        for t0,tail in((45,'none'),(45,'const'),(30,'const+tail'),(25,'const+tail'),(20,'const+tail')):
            e=np.arange(t0,79.1,2.); X=T*(np.exp(-e[:-1]/T)-np.exp(-e[1:]/T)); r=[]
            for k in('p','n'):
                v=(x.hit-x.acc) if k=='p' else 1-(x.hit-x.acc); h=np.histogram(x.t,e,weights=v)[0]; s=np.sqrt(np.maximum(np.histogram(x.t,e,weights=(x.hit if k=='p' else 1-x.hit).astype(float))[0],1)); dt=np.diff(e)
                if tail=='none': f=lambda t,B:B*X; p0=[h.sum()/X.sum()]; bd=([0],[np.inf])
                elif tail=='const': f=lambda t,B,c:B*X+c*dt; p0=[h.sum()/X.sum(),0.]; bd=([0,0],[np.inf,np.inf])
                else: f=lambda t,B,c,a,u:B*X+c*dt+a*u*(np.exp(-(e[:-1]-t0)/u)-np.exp(-(e[1:]-t0)/u)); p0=[h.sum()/X.sum(),h[-1]*.02,h[0]*.2,6.]; bd=([0,0,0,2],[np.inf,np.inf,np.inf,15])
                p,c=curve_fit(f,e[:-1],h,p0,s,absolute_sigma=True,bounds=bd,maxfev=20000); r+=[p[0],c[0,0]**.5,(((h-f(0,*p))/s)**2).sum(),p[1] if len(p)>1 else 0,p[3] if len(p)>3 else 0]
            P=r[0]/(r[0]+r[5]); R.append(dict(E=f'{lo}-{hi}',arm='all' if arm<0 else 'ABCD'[arm],t0=t0,model=tail,P=P,e=np.hypot(r[1]*r[5],r[6]*r[0])/(r[0]+r[5])**2,chi2_p=r[2],chi2_n=r[7],const_p_Hz=r[3]/b*1e3,const_n_Hz=r[8]/b*1e3,tau_p=r[4],tau_n=r[9],nb=len(X)))
R=pd.DataFrame(R); R.to_csv(O+'pwall_data.csv',index=False); print(R[(R.arm=='all')|(R.E=='3-9')].round(4).to_string())
