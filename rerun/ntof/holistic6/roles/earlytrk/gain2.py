"""gain2.py -- (a) 2.2 MeV edge with other windows and background orders; (b) end of the capture spectrum 4.5-8 MeV after 12B + constant (40-79 ms, tau 29.14 ms) are taken off, each time bin against 12-20 ms at free gain.  All plastic pulses, runs >= 84, response curves of role response.  -> gain2.csv"""
import glob,numpy as np,pandas as pd; from scipy.ndimage import gaussian_filter1d as sm
P='../../holistic/trigger/pulses/'; TAU=29.14; T=np.r_[3,5,8,12,20,27,40,79.]; BAR={(4,1):'A1',(4,2):'A2',(6,1):'C1',(6,2):'C2'}; WIN=dict(A1=(62,112),A2=(62,112),C1=(95,175),C2=(95,165)); CU=pd.read_csv('../../holistic4/response/curves.csv').query("per=='prod'"); BM=np.arange(30,400,1.); BE=np.arange(3,12.01,.05); H={}; F={}
for f in sorted(glob.glob(P+'*.parquet')):
    if 'bunches' in f or int(f.split('run_')[1].split('_')[0])<84: continue
    d=pd.read_parquet(f); d=d[d.det.isin([4,6])]; j=np.digitize(d.t_ns.to_numpy()/1e6,T)-1; k=(j>=0)&(j<len(T)-1)
    for (i,c),b in BAR.items():
        m=((d.det==i)&(d.detn==c)).to_numpy()&k; mv=d.mV.to_numpy()[m]; q=CU[CU.bar==b]; e,v=np.r_[0,q.E],np.r_[0,q.mV]; E=np.where(mv<v[-1],np.interp(mv,v,e),e[-1]+(mv-v[-1])/(v[-1]-v[-2])*(e[-1]-e[-2])); H[b]=H.get(b,0)+np.histogram2d(j[m],mv,[np.arange(len(T)),BM])[0]; F[b]=F.get(b,0)+np.histogram2d(j[m],E,[np.arange(len(T)),BE])[0]
G=np.linspace(.95,1.05,201)
def best(r,eg0=1.): i=int(np.clip(r.argmin(),15,185)); pf=np.polyfit(G[i-15:i+16]-G[i],r[i-15:i+16],2); return G[i]-pf[1]/2/pf[0],max(pf[0],1)**-.5
O=[]; x=(BM[1:]+BM[:-1])/2; xe=(BE[1:]+BE[:-1])/2; L=lambda a,b:TAU*(np.exp(-a/TAU)-np.exp(-b/TAU))
for b in WIN:
    h=H[b]; ref=h[3]; R=sm(ref,2.)
    for nm,dl,dh,o in (('edge',0,0,2),('edge wide',-6,15,2),('edge narrow',5,-10,1),('edge cubic',-6,15,3)):
        lo,hi=WIN[b][0]+dl,WIN[b][1]+dh; u=(x>lo)&(x<hi); s=(x-(lo+hi)/2)/50
        for k in (0,1,2):
            y=h[k]; r=[]
            for g in G: M=np.c_[np.interp(x/g,x,R),np.vander(s,o+1)][u]; v=y[u]+(y.sum()/ref.sum())**2*ref[u]/3+1; A=M/v[:,None]**.5; Y=y[u]/v**.5; p,*_=np.linalg.lstsq(A,Y,rcond=None); r.append(((Y-A@p)**2).sum())
            g,e=best(np.array(r)); O.append((nm,b,T[k],T[k+1],g,e,min(r)/(u.sum()-o-3)))
    f=F[b]; late=f[6]; sc=[L(T[k],T[k+1])/L(40,79) for k in range(7)]
    for nm,lo,hi,sc0 in (('end 4.5-8',4.5,8,1.),('end 5.5-8.5',5.5,8.5,1.),('end 5.5-8.5, late x1.05',5.5,8.5,1.05)):
        C=[f[k]-sc0*sc[k]*late for k in range(7)]; Vr=f[3]+sc[3]**2*late; R=sm(C[3],3.); u=(xe>lo)&(xe<hi); nr=6; idx=np.arange(u.sum())//4
        for k in (0,1,2):
            r=[]; y=np.bincount(idx,C[k][u]); v=np.bincount(idx,(f[k]+sc[k]**2*late)[u]); a0=C[k][u].sum()/C[3][u].sum(); v=v+a0**2*np.bincount(idx,Vr[u])
            for g in G: t=np.bincount(idx,(np.interp(xe/g,xe,R)/g)[u]); a=(t*y/v).sum()/(t*t/v).sum(); r.append(((y-a*t)**2/v).sum())
            g,e=best(np.array(r)); O.append((nm,b,T[k],T[k+1],g,e,min(r)/(len(y)-2)))
O=pd.DataFrame(O,columns='handle bar lo hi g eg chi'.split()); O.to_csv('gain2.csv',index=False); O['s']=[f'{a:.4f}+-{e:.4f} ({c:.1f})' for a,e,c in zip(O.g,O.eg,O.chi)]; print(O.pivot(index=['handle','lo'],columns='bar',values='s').to_string()); R=[]
for (h,lo),z in O.groupby(['handle','lo']): w=1/z.eg**2; m=(z.g*w).sum()/w.sum(); print(h,lo,'weighted %.4f+-%.4f, chi2 %.1f/3, plain mean %.4f +- %.4f'%(m,w.sum()**-.5,(((z.g-m)/z.eg)**2).sum(),z.g.mean(),z.g.std()/2))
