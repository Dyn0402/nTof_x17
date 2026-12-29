"""fig.py -> fig_slow.png: (a) 478 keV monitor and data/Geant4 per window (3He); (b) 1-2.5 MeV pulses of 3He from 1 to 40 ms, data, Geant4 prompt and wandered"""
from wfit import *; import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from decay import spl,T2
O=pd.read_csv('mon2.csv'); g=O[O.bar.isin(['A1','A2','B2','C1','D1'])&(O.t0>2)]; m=g.groupby('t0').agg(d=('data','sum'),s=('side','sum'),G=('G4','sum'),S=('G4side','sum'),e=('eG4',lambda x:(x**2).sum()**.5)); r=(m.d-m.s)/(m.G-m.S); tm=np.sqrt(m.index*g.groupby('t0').t1.first())
f,ax=plt.subplots(1,2,figsize=(11,4)); tc=np.sqrt(T[1:]*T[:-1]); a=ax[0]; a.errorbar(tm,r/r.iloc[2:4].mean(),r*m.e/m.G/r.iloc[2:4].mean(),fmt='ks-',label='478 keV photons, B$_4$C (beam monitor)')
for k,c,l in(('soft','C0','1-1.75 MeV'),('step','C2','1.75-2.5 MeV'),('hard','C3','3-7 MeV')):
    d,v,e,ve=D('3He',k); G=split_=None; H=Z['H_3He'][0]; N=Z['N_3He'][0]; u,w=WN[k][2:]; q=(d-e)/(H+N)[:,:,u:w].sum((0,2)); a.plot(tc,q/q[4],'o-',c=c,label=l+', $^3$He')
a.axhline(1,c='.7',lw=.8); a.set_xscale('log'); a.set_xlabel('time after the proton pulse [ms]'); a.set_ylabel('data / Geant4, relative to 5-7 ms'); a.legend(fontsize=8,loc='lower center'); a.set_ylim(.3,1.3)
b=ax[1]; x=X['3He']; S=spl('3He',2); P0=split('3He',1.); L=pd.read_csv('latehall.csv'); L=L[(L.arms=='ABCD')&(L.win=='low')&(L.t1-L.t0<12)]
dd=sum(D('3He',k)[0] for k in('soft','step')); ee=sum(D('3He',k)[2] for k in('soft','step')); p=sum(P0[k][0,0].sum(0) for k in('soft','step')); w=sum(P0[k][0,1].sum(0) for k in('soft','step')); dt=np.diff(T); tl=np.sqrt(L.t0*L.t1); dl=L.t1-L.t0
b.plot(np.r_[tc,tl],np.r_[dd/dt,L.data/dl],'ko',label='data (captures)'); b.plot(np.r_[tc,tl],np.r_[(p+w+ee)/dt,L.G4all/dl],'C1-',label='Geant4, all'); b.plot(np.r_[tc,tl],np.r_[p/dt,L.prompt/dl],'C0--',label='direct neutrons'); b.plot(np.r_[tc,tl],np.r_[w/dt,L.wand/dl],'C3:',label='wandered > 1 ms in the hall')
b.set_xscale('log'); b.set_yscale('log'); b.set_xlabel('time after the proton pulse [ms]'); b.set_ylabel('pulses 1-2.5 MeV per ms and 7e12 protons'); b.legend(fontsize=8); f.tight_layout(); f.savefig('fig_slow.png',dpi=130)
