"""figfinal.py -- fig_final.png (time windows, spectra, P) from interim_time.csv, spec_dm.csv, pairs_dm.csv; prints the trigger factors"""
import numpy as np,pandas as pd,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
t=pd.read_csv('interim_time.csv'); d=pd.read_csv('/media/ucla/work/ntof_pass2/holistic/early/tcomp.csv')[:8]; S=pd.read_csv('spec_dm.csv'); R=pd.read_csv('pairs_dm.csv'); T=np.r_[d.t,d.t.iloc[-1]*2**.5]; x=np.sqrt(T[1:]*T[:-1]); lw=np.log(T[1:]/T[:-1])
C={'3He':'#c23b22','none':'#2b5c8a','B4C':'#3f8f4f'}; f,a=plt.subplots(1,3,figsize=(14,4.3))
for c,s,l in(('3He','he','³He, G4 drawn wrap'),('3He','w20','³He, G4 2 mm wrap'),('none','jn','no target, G4'),('B4C','b4h','B$_4$C, G4')):
    q=t[t.set==s]; a[0].errorbar(x,q.H/lw,q.e_H/lw,color=C[c],ls='-' if s!='he' else ':',label=l)
for c in C: a[0].plot(x,d['H_'+c]/lw,'o',color=C[c],label={'3He':'³He','none':'no target','B4C':'B$_4$C'}[c]+', data')
a[0].set(xscale='log',yscale='log',xlabel='time after the flash [ms]',ylabel='counts per pulse and unit of ln t',title='plastics, 1.0–1.75 MeV'); a[0].set_ylim(40,2e4); a[0].legend(fontsize=7,loc='upper left',ncol=2)
E=np.r_[S.E0,S.E1.iloc[-1]]; m=(E[1:]+E[:-1])/2; w=np.diff(E)
for c,dc,s in(('3He','3He prod','w20'),('none','none','jn'),('B4C','B4C','b4h')): a[1].plot(m,S['d_'+dc]/w,'o',color=C[c]); a[1].stairs(S['m_'+s]/w,E,color=C[c])
a[1].set(yscale='log',xlabel='plastic energy [MeV]',ylabel='counts per pulse and MeV',title='1–20 ms, points data, lines G4',ylim=(1,3e4))
for c,dc,s in(('3He','3He prod','w20'),('none','none','jn'),('B4C','B4C','b4h')):
    for sc,k,o in(('data',dc,'o-'),('mc',s,'s:')): q=R[(R.src==sc)&(R.cfg==k)&(R.E0>0)&(R.E0<6)].groupby('E0').agg(p=('pair','sum'),s=('single','sum'),e=('e',lambda v:(v**2).sum()**.5)); a[2].errorbar(q.index+.25,q.p/q.s,q.e/q.s,fmt=o,color=C[c],mfc=None if sc=='data' else 'w')
a[2].set(xlabel='plastic energy [MeV]',ylabel='P(wall pulse | plastic pulse)',title='full: data, open: G4',ylim=(0,.22)); [z.grid(alpha=.25) for z in a]; f.tight_layout(); f.savefig('fig_final.png',dpi=140)
for lab,k in(('hardware edge',R.E0==-1),('pairs >= 2 MeV',R.E0>=2),('pairs >= 3 MeV',R.E0>=3)):
    q=R[k].groupby(['src','cfg']).agg(p=('pair','sum'),s=('single','sum'),e=('e',lambda v:(v**2).sum()**.5))
    for dc,ms in(('3He prod',('he','w20')),('B4C',('b4h',)),('none',('jn',))):
        for s in ms: D,M=q.loc['data',dc],q.loc['mc',s]; print(lab,dc,s,f'data {D.p:.1f} mc {M.p:.1f}+-{M.e:.1f} ratio {D.p/M.p:.2f}+-{D.p/M.p*np.hypot(M.e/M.p,D.e/D.p):.2f} | singles {D.s/M.s:.2f} | P {(D.p/D.s)/(M.p/M.s):.2f}' if M.s else f'data {D.p:.1f} mc {M.p:.1f}+-{M.e:.1f} ratio {D.p/M.p:.2f}')
print('accidentals share, hardware edge',R[(R.E0==-1)&(R.cfg=='3He prod')][['pair','acc']].sum().to_dict())
