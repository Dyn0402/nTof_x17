"""absolute comparison, narrow sample (trigger < 20 mm, |h1| < 60, chord < .45): ring's weighted Geant4 (capsule + Al) by size of the slope residual; which part of the off tracks has a TRUE slope that is off"""
from p1 import *
s=s[(s.h1.abs()<60)&s.cl2.abs().lt(.45)&s.ch2.abs().lt(.45)].copy(); m=pd.read_parquet('../../holistic9/ring/mod_r2.parquet'); m['a2l']=np.where(m.t==m.pair.str[0],m.pair.str[1],m.pair.str[0]); m=m[(m.c1.abs()<20)&(m.h1.abs()<60)&(m.su.abs()<.45)&(m.sv.abs()<.45)].copy()
m['ru']=m.tmu-m.su; m['rh']=m.tmv-m.sv; m['r']=np.maximum(m.ru.abs(),m.rh.abs()); m['tr']=np.maximum((m.t2u-m.su).abs(),(m.t2v-m.sv).abs()); s['r']=s.mxr2
B=[0,.1,.2,.3,.4,.5,1]
for a in ('ACD','A','C','D'):
    k=m.a2l.isin(list(a)); d=np.histogram(s.r[s.arm2.isin(list(a))],B)[0]; h=np.histogram(m.r[k],B,weights=m.w[k])[0]; h2=np.histogram(m.tr[k],B,weights=m.w[k])[0]; id_=m[k&(m.r>.2)].groupby('id').w.sum(); o=m.w[k&(m.r>.2)].sum(); print(a,'data',d,d.sum(),'Geant4',h.round(1),h.sum().round(1),'true slopes',h2.round(1),'ratio',(d/h).round(2),'| off: data %d, Geant4 %.1f +- %.1f, share %.2f / %.2f'%(d[2:].sum(),o,(id_**2).sum()**.5,d[2:].sum()/d.sum(),o/h.sum()))
print('Geant4: measured off whose true slope is off by > .15: %.2f'%(m.w[(m.r>.2)&(m.tr>.15)].sum()/m.w[m.r>.2].sum()))
z=(s.doca<20)&(s.vy.abs()<45)&s.vax.between(60,150); zm=(m.doca<20)&(m.vy.abs()<45)&m.vax.between(60,150); print('ring 60-150 inside the narrow sample: data',z.sum(),'Geant4 %.1f'%m.w[zm].sum(),'true slope off .15 in Geant4 %.2f'%(m.w[zm&(m.tr>.15)].sum()/m.w[zm].sum()),'data residual hist',np.histogram(s.r[z],B)[0],'Geant4',np.histogram(m.r[zm],B,weights=m.w[zm])[0].round(1))
