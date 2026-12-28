"""figbase.py -- track share with the edge source, 12 g fibre rows, fig_base.png"""
import pandas as pd,numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
six=['A1','A2','B2','C1','C2','D1']; D,M=pd.read_csv('base_data.csv'),pd.read_csv('base_mc.csv'); m=lambda s:M[(M.set==s)&M.bar.isin(six)].sum(numeric_only=True); a=lambda s:M[M.set==s].sum(numeric_only=True)
f=m('none').trig/m('none sheet').trig
for t in('none','B4C','3He'):
    for e in(None,'edge none nolead','edge 3He lead' if t=='3He' else 'edge none lead'):
        x=m(t); T,K,v=x.trig,x.trk,x.v_trk
        if e: y=m(e); T+=f*y.trig; K+=f*y.trk; v+=f*f*y.v_trk
        print(f'{t:5s}{str(e):18s} track share {K/T:.3f} +- {v**.5/T:.3f}')
fr=(16.4-12)/(16.4-6.7); d=D[D.per=='3He']; dt=d[d.bar.isin(six)].trig.sum()
for q in('soft','hard','trig'):
    s=(m if q=='trig' else a); n=s('3He')[q]-fr*(s('3He sheet')[q]-s('3He sheet 0.9mm')[q])*s('3He')[q]/s('3He sheet')[q]; er=(s('3He')['v_'+q]+fr**2*(s('3He sheet')['v_'+q]+s('3He sheet 0.9mm')['v_'+q])*(s('3He')[q]/s('3He sheet')[q])**2)**.5; dd=dt if q=='trig' else d[q].sum(); print('12 g fibre',q,round(n,1),'+-',round(er,1),'data/G4 %.2f +- %.2f'%(dd/n,dd/n*er/n))
fig,ax=plt.subplots(1,3,figsize=(12.5,3.9)); X=np.arange(3); T=['none','B4C','3He']; P=lambda x:x.p3/x.s3; E=lambda x:x.v_p3**.5/x.s3
dd=[D[(D.per==t)&D.bar.isin(six)].sum(numeric_only=True) for t in T]; ax[0].plot(X,[P(x) for x in dd],'ko',label='data')
for s,c,l,o in((' sheet','tab:orange','Geant4, with sheet',-.1),('','tab:blue','Geant4, no sheet',.1)): ax[0].errorbar(X+o,[P(m(t+s)) for t in T],[E(m(t+s)) for t in T],fmt='s',mfc='none',color=c,label=l)
ax[0].set_ylim(0,.24); ax[0].set_xticks(X,['no target','B4C','³He']); ax[0].set_ylabel('share of plastic pulses > 3 MeV with a wall pulse'); ax[0].legend(fontsize=8)
R=pd.read_csv('table.csv'); R=R[R.sheet=='no']
for i,(q,c) in enumerate((('soft','tab:green'),('hard','tab:red'),('trig','tab:purple'))):
    for e,mk in(('no edge','o'),('edge + lead','^')): z=R[R.edge==e].set_index('target').loc[T]; ax[1].errorbar(X+(i-1)*.12,z['R_'+q],np.hypot(z['st_'+q],z['sc_'+q]),fmt=mk,color=c,mfc='none' if mk=='^' else c,label={'soft':'1-1.75 MeV','hard':'3-7 MeV','trig':'triggers'}[q]+(', edge source + lead' if mk=='^' else ''))
ax[1].axhline(1,c='gray',lw=.8); ax[1].set_ylim(.8,3.5); ax[1].set_xticks(X,['no target','B4C','³He']); ax[1].set_ylabel('data / Geant4'); ax[1].legend(fontsize=6.5,ncol=2,loc='upper center')
for t,c in zip(T,('tab:gray','tab:cyan','tab:blue')):
    y=[];ey=[]
    for w in('1.0079-4','4-7','7-19.95'): u=pd.read_csv(f'base_data_t{w}.csv'); v=pd.read_csv(f'base_mc_t{w}.csv'); h=v[v.set==t]; y.append(u[u.per==t].hard.sum()/h.hard.sum()); ey.append(y[-1]*h.v_hard.sum()**.5/h.hard.sum())
    ax[2].errorbar([2,5.3,11.8],y,ey,fmt='o-',color=c,label={'none':'no target','3He':'³He'}.get(t,t)); print(t,'hard by time',np.round(y,2),np.round(ey,2))
ax[2].axhline(1,c='gray',lw=.8); ax[2].set_ylim(.8,3.3); ax[2].set_xlabel('time after the flash [ms]'); ax[2].set_ylabel('data / Geant4, 3-7 MeV'); ax[2].legend(fontsize=8); fig.tight_layout(); fig.savefig('fig_base.png',dpi=140)
