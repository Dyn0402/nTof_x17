"""capc.py -- clean control: Al cascades in the capsule (own Geant4) against capture tracks of A, C with |px| < 20 / 40 mm, sideband 40-80 mm removed, 12B removed with its late share"""
import sim,pandas as pd,numpy as np; pd.set_option('display.width',250); S=pd.DataFrame(sim.run('cap')); S.to_csv('sim_cap.csv',index=False); print(S.to_string())
q=pd.read_csv('split.csv'); r=pd.read_csv('../refcap10/data.csv'); r=r[(r.lo>=3)&(r.hi<=16)&(r.cl=='par')].groupby(['sel','arm'])[['raw','un','late','cap']].sum()
def val(bins,a,lo,hi):
    f=r.loc[[(b,a) for b in bins]].sum(); return f
K=['Pnb','Pop','Wnb','Wop']; U=dict(Pnb=.64,Pop=.20,Wnb=.61,Wop=.25)
for rng_,bins in(((0,20),['b0','b10']),((0,40),['b0','b10','b20','b30'])):
    T={k:[0,0,0] for k in K}
    for a in'AC':
        side=val(['b40','b60'],a,0,0); cen=val(bins,a,0,0); bg=side.cap*(rng_[1]/40.); fb=min(bg/cen.cap,1)
        for k in K:
            def cap(f,lo,hi):
                e=q[(q.win=='early')&(q.arm==a)&(q.lo>=lo)&(q.hi<=hi)]; l=q[(q.win=='late')&(q.arm==a)&(q.lo>=lo)&(q.hi<=hi)]; n=e.N.sum(); x=(e[k]*e.N).sum()/n; ex=((e['e'+k]*e.N)**2).sum()**.5/n; y=(l[k]*l.N).sum()/l.N.sum(); fl,fu=f.late/f.raw,f.un/f.raw; return (x-fl*y-fu*U[k])/(1-fl-fu),ex/(1-fl-fu)
            c,ec=cap(cen,*rng_); s,es=cap(side,40,80); v=(c-fb*s)/(1-fb); e=np.hypot(ec,fb*es)/(1-fb); w=cen.cap*(1-fb); T[k][0]+=w*v; T[k][1]+=w; T[k][2]+=(w*e)**2
            if k=='Pnb': print(rng_,a,'sideband share under the peak %.2f; raw capture share %.2f, sideband %.2f'%(fb,c,s))
    m=S[(S.tag==('0-20' if rng_[1]==20 else 'on'))]; 
    for k,kk in zip(K,sim.K4): g=m[m.arms=='all arms'].iloc[0]; print('  ',rng_,k,'data %.2f+-%.2f'%(T[k][0]/T[k][1],T[k][2]**.5/T[k][1]),' Geant4 %.2f+-%.2f (A C %.2f)'%(g[kk],g['e '+kk],m[m.arms=='A C'].iloc[0][kk]))
