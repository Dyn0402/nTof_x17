"""yield.py -- item 2: capture part of the capsule tracks = rate - 12B - cosmics (both fitted at 26-74 ms, lifetime fixed 29.14 ms), against Geant4 captures at the measured pose x chamber yield, per slice. -> yield.csv, fig_time_A_C.png"""
import numpy as np,pandas as pd,sys; sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic/yields'); import lib as Y; import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R=pd.read_csv('origin.csv'); YL={'A':(.81,.04),'C':(.67,.03)}; T=29.14; G=pd.read_parquet('cache/g4sel_moved.parquet'); GL=pd.read_parquet('cache/g4sel_lib.parquet'); S=[(2,3),(3,4),(4,5),(5,6),(6,7),(7,8),(8,10),(10,12),(12,15),(15,20)]; O=[]; FT={}
R=R[~((R.arm=='A')&(R.cls=='ded')&(R.lo<8))&~((R.arm=='C')&(R.cls=='ded')&(R.lo<8))]; R=R[R.lo>=1.5]; R['w']=1/R.err**2
Q=R.assign(rw=R.rate*R.w).groupby(['arm','c','lo','hi']).agg(rw=('rw','sum'),w=('w','sum')).reset_index(); Q['rate']=Q.rw/Q.w; Q['err']=Q.w**-.5; Q['mid']=(Q.lo+Q.hi)/2; dt=Q.hi-Q.lo; Q['eb']=(np.exp(-Q.lo/T)-np.exp(-Q.hi/T))*T/dt
fg,ax=plt.subplots(1,2,figsize=(11,4.6),sharey=True)
for k,a in enumerate('AC'):
    for c in ('capsule','far','near'):
        q=Q[(Q.arm==a)&(Q.c==c)].sort_values('lo'); l=q[q.lo>=26]; A=np.c_[l.eb,np.ones(len(l))]/l.err.to_numpy()[:,None]; x,*_=np.linalg.lstsq(A,l.rate/l.err,rcond=None); cv=np.linalg.inv(A.T@A); chi=((l.rate-l.eb*x[0]-x[1])**2/l.err**2).sum(); print(a,c,'12B per pulse %.3f+-%.3f'%(x[0]*T,cv[0,0]**.5*T),'constant per ms %.5f+-%.5f'%(x[1],cv[1,1]**.5),'chi2 %.1f/%d'%(chi,len(l)-2)); FT[a,c]=(x,cv)
        for lo,hi in S:
            z=q[(q.lo>=lo)&(q.hi<=hi)]; h=z.hi-z.lo; n=(z.rate*h).sum(); e=((z.err*h)**2).sum()**.5; b=(z.eb*h).sum(); bg=b*x[0]+(hi-lo)*x[1]; eb=np.sqrt(b*b*cv[0,0]+(hi-lo)**2*cv[1,1]+2*b*(hi-lo)*cv[0,1]); g=G[(G.a==a)&G.ms.between(lo,hi)&(G.dca<30 if c=='capsule' else G.dca>60 if c=='far' else G.dca.between(30,60))].w; s=g.sum()*YL[a][0]; es=(g**2).sum()**.5*YL[a][0]; net=n-bg; en=np.hypot(e,eb)
            O.append(dict(arm=a,c=c,lo=lo,hi=hi,tracks=n,e=e,b12=b*x[0],cosmic=(hi-lo)*x[1],net=net,e_net=en,e_sys=.05*n,g4=s,e_g4=es,ratio=net/s if s else np.nan,e_ratio=net/s*np.sqrt((en/net)**2+(es/s)**2+(YL[a][1]/YL[a][0])**2+(.05*n/net)**2) if s else np.nan))
O=pd.DataFrame(O); O.to_csv('yield.csv',index=False); print(O.round(3).to_string())
b=np.r_[np.arange(1.5,12,.5),np.arange(12,31,1.)]; m=(b[1:]+b[:-1])/2; f=np.geomspace(1.5,30,400)
for k,a in enumerate('AC'):
    q=O[(O.arm==a)&(O.c=='capsule')]; tot=G[(G.a==a)&(G.dca<30)].w.sum()*YL[a][0]; sh=Y.shape(b,.5); sh0=Y.shape(np.r_[Y.t_of_E(2.),Y.t_of_E(1e-3)],.5).sum(); fl=Y.shape(b,0.)
    r=Q[(Q.arm==a)&(Q.c=='capsule')&(Q.hi<=30)]; ax[k].errorbar(r.mid,r.rate,r.err,xerr=(r.hi-r.lo)/2,fmt='o',ms=3,color='k',lw=.8,label='data, tracks from the capsule'); x=FT[a,'capsule'][0]; e=np.exp(-m/T); ax[k].plot(m,x[0]*e+x[1],'--',color='#2c7fb8',label='$^{12}$B and cosmics, from 26-74 ms'); y=x[0]*e+x[1]; g=tot*sh/np.diff(b)/sh0; ax[k].plot(m,y+g,color='#c0392b',label='+ Geant4 captures (capsule at its measured place)'); 
    nn=q[(q.lo>=3)&(q.lo<12)].net.sum(); fs=fl/np.diff(b); ii=(b[:-1]>=3)&(b[1:]<=12); ax[k].plot(m,y+fs*nn/(fs*np.diff(b))[ii].sum(),':',color='#31a354',label='+ shape of the neutron flux, same 3-12 ms sum')
    r=Q[(Q.arm==a)&(Q.c=='far')&(Q.hi<=30)]; ax[k].errorbar(r.mid,r.rate,r.err,fmt='s',ms=3,mfc='none',color='#8c6bb1',lw=.8,label='data, more than 60 mm from the axis'); ax[k].set(xlabel='time since the γ flash [ms]',title=f'chamber {a}',ylim=(0,.95)); ax[k].grid(alpha=.25)
ax[0].set_ylabel('tracks per ms and 7×10$^{12}$ protons'); ax[0].legend(frameon=False,fontsize=8); fg.tight_layout(); fg.savefig('fig_time_A_C.png',dpi=150)
