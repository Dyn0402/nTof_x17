"""side.py -- A-C pairs: through-going electrons under the signal cuts from the side band (midpoint 30-60 mm from the axis, same other cuts), after subtraction of accidentals; transfer factor from the cosmics; Geant4 scintillator 12B as a check."""
import sys; sys.argv=['c2.py','both']; from c2 import *; from s4_src import prep,rd
def sb(d): return base(d)&(d.doca<20)&d.vax.between(30,60)&((d.vy-CAP[1]).abs()<45)
k=K[K.pair=='AC']; tf=sig(k).sum()/sb(k).sum(); et=tf*np.sqrt(1/sig(k).sum()+1/sb(k).sum()); print('transfer cosmics %.3f +- %.3f'%(tf,et),sig(k).sum(),sb(k).sum()); E=np.arange(110,181,10.); C2=pd.read_csv('cross_counts_both.csv'); O=[]
for lo,hi in ((5,12),(12,25),(25,76)):
    j=J[(J.pair=='AC')&(J.ms>=lo)&(J.ms<hi)]; m=mixing('A','C',lo,hi); r=C2[(C2.pair=='AC')&(C2.lo>=lo)&(C2.hi<=hi)&(C2.cut=='signal')].accid.sum(); s=r/sig(m).sum(); a=np.histogram(m.open[sig(m)],E)[0]*s; b=np.histogram(m.open[sb(m)],E)[0]*s; d=np.histogram(j.open[sig(j)],E)[0]; S=np.histogram(j.open[sb(j)],E)[0]; t=(S-b)*tf; e=np.sqrt(S)*tf
    print(lo,hi,'data',d,d.sum(),'accidental',a.round(1),'through',t.round(1),'+-',e.round(1),'| sum %.1f +- %.1f'%((a+t).sum(),np.hypot(np.sqrt((e**2).sum()),et/tf*t.sum())),'| 109-150: data',d[:4].sum(),'exp %.1f'%(a+t)[:4].sum()); O+=[dict(lo_ms=lo,hi_ms=hi,open_lo=E[i],data=d[i],accid=a[i],through=t[i],through_err=e[i]) for i in range(7)]
pd.DataFrame(O).to_csv('opening_AC_sideband.csv',index=False)
G=[]
for p in ('g4/pl[1-9]*.parquet','g4/ls[1-9]*.parquet','g4/wl[1-9]*.parquet'):
    q=prep(rd(p)); q=q[q.trig&q.ins].drop_duplicates(['ev','arm']); G.append(q[q.arm==2].merge(q[q.arm==3],on='ev',suffixes=('1','2')))
j=pd.concat(G); rng=np.random.default_rng(1); P=lambda s:j[[f'g{x}0{s}' for x in 'xyz']].to_numpy(float)
def Dd(s): d=j[[f'p{x}0{s}' for x in 'xyz']].to_numpy(float); d=d/np.linalg.norm(d,axis=1)[:,None]; d+=rng.normal(size=d.shape)*.025; d/=np.linalg.norm(d,axis=1)[:,None]; return d*np.sign((P(s)*d).sum(1))[:,None]
doca,V,b=lines(P(1),Dd(1),P(2),Dd(2)); op=np.degrees(np.arccos(np.clip(b,-1,1))); print('G4 through-goers',len(j),'opening shape %',(100*np.histogram(op,E)[0]/len(j)).round(1)); jj=J[(J.pair=='AC')&(J.ms>=25)&base(J)]; print('data same, all prompt %',(100*np.histogram(jj.open,E)[0]/len(jj)).round(1)); print('doca<20: G4 %.2f data %.2f'%((doca<20).mean(),(jj.doca<20).mean()))
