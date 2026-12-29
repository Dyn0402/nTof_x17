"""size.py -- thermal fluence in the hall from Geant4's thin aluminium; iron mass (thin) and iron area (black) needed against distance -> size.csv, fig_budget.png"""
import pandas as pd,numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
A=pd.read_csv('parts_all.csv'); a=A[(A.Z==13)&(A.grp.str.startswith('aluminium'))&A.kg.gt(0)]; N=6.022e23/26.98*1e3*.975*.231e-24; F={}
for lo,hi in((0,1300),(1300,2500),(2500,4000),(4000,9000)):
    s=a[(a.d>=lo)&(a.d<hi)].groupby('per').agg(c=('cap','sum'),kg=('kg','sum')); s['phi']=s.c/s.kg/N; F[lo]=s.phi; print(lo,hi,s.round(1).to_string())
M=dict(none=86,B4C=183,**{'3He':651}); K=7.5e-4; Nf=6.022e23/55.85*1e3*2.56e-24; absn=dict(none=1360912.-162308-58006,B4C=1662983.-25970-37555,**{'3He':4157094.-78412-44088}); R=[]
for d in(1,1.5,2,3,4,5):
    ph=F[0] if d<1.3 else F[1300] if d<2.5 else F[2500] if d<4 else F[4000]
    for p in M: c=M[p]*d*d/K; R.append(dict(d_m=d,per=p,captures=c,share_of_all=c/absn[p],thin_iron_t=c/(Nf*ph[p])/1e3,black_area_m2=c/(ph[p]/4)/1e4,sphere_m2=4*np.pi*d*d))
R=pd.DataFrame(R); R.to_csv('size.csv',index=False); print(R.round(2).to_string())
E=pd.read_csv('eff.csv'); C=pd.read_csv('cand.csv').set_index('src'); fig,ax=plt.subplots(1,2,figsize=(10.5,4.2)); plt.rcParams['font.size']=10.5
x=np.linspace(.4,6,100)
for (p,c) in zip(M,('#4477aa','#228833','#cc3311')): ax[0].plot(x,M[p]*x*x/K/absn[p],color=c,label={'none':'no target','B4C':'B$_4$C','3He':'$^3$He'}[p])
ax[0].axhline(1,color='k',ls='--',lw=1); ax[0].text(3.1,1.12,'every capture in the room',fontsize=9); ax[0].set(yscale='log',xlabel='distance of the iron [m]',ylabel='extra iron captures needed / all captures',title='Neutrons needed',ylim=(.02,40)); ax[0].legend(frameon=False,loc='lower right')
from delay import shape,z,T
f=lambda k:z['1_3He_'+k].sum(0); m=f('m'); e=np.sqrt(f('v')+(.1*f('g'))**2+(.2*f('e'))**2); t=(T[1:]*T[:-1])**.5; w=np.diff(np.log(T))*m.sum()
q=pd.read_parquet('tal.parquet'); q=q[(q.per=='3He')&(q.kind==1)&(q.Z==26)&q.tag.isin(['iron','concrete'])&q.tb.between(25,35)]; ed=10**((np.arange(25,37)-1)/8.)/1e3; s=q.groupby('tb').w.sum().reindex(range(25,36)).to_numpy(); h=np.diff(np.interp(np.log(T),np.log(ed),np.r_[0,np.cumsum(s)])); b=shape(0,.2)
ax[1].errorbar(t,m/w,e/w,fmt='ks',ms=5,label='missing pulses, $^3$He'); ax[1].stairs(b/b.sum()*m.sum()/w,T,color='#cc3311',label='beam neutrons, delay 0.2 ms'); ax[1].stairs(h/h.sum()*m.sum()/w,T,color='#4477aa',label='captures in hall iron (Geant4)'); ax[1].set(xscale='log',xlabel='time after the flash [ms]',ylabel='share per unit of ln(time)',title='Time shape'); ax[1].set_xticks([1,2,5,10,20],['1','2','5','10','20']); ax[1].minorticks_off(); ax[1].legend(frameon=False,fontsize=9)
[a.spines[['top','right']].set_visible(False) for a in ax]; plt.tight_layout(); plt.savefig('fig_budget.png',dpi=130)
