"""b3: gain memory with the pulse list from 1 July (no artificial start), own two-state model with refgain's constants; bias of slopes and ratios"""
import pandas as pd,numpy as np
p=pd.read_parquet('../gainmem/pulses.parquet'); G=np.arange(1784600000,1786400000,60.); I=np.histogram(p.unix_ts,np.r_[G,G[-1]+60],weights=p.intensity_e10)[0]; I0=np.median(np.convolve(I,np.ones(60)/60,'same')[I>0]); I=I/I0
K={'A':(.18,1.7,10.),'C':(.15,1.6,6.),'D':(.15,1.1,4.5)}; M={}
for a,(s,tl,tr) in K.items():
    k=1/tl-1/tr; n=np.zeros(len(G)); x=k/(k+1/tr)
    for i in range(len(G)): x+=(k*I[i]*(1-x)-x/tr)/60; n[i]=x
    M[a]=np.log(1-s*n/(k/(k+1/tr)))
for d in ('2026-07-23','2026-07-24','2026-07-25','2026-07-26','2026-08-09'):
    u=pd.Timestamp(d).timestamp(); print(d,'dose by 3 h',[round(float(I[(G>=u+h*3600)&(G<u+(h+3)*3600)].mean()),2) for h in range(0,24,3)])
T=pd.read_csv('eff.csv'); T=T[(T.tag=='loose')&(T.ch!='B')]; T['when']=pd.to_datetime(T.acq.str.extract(r'__(\d{6}_\d\dH\d\d)')[0],format='%y%m%d_%HH%M'); T['u']=(T.when-pd.Timestamp(0)).dt.total_seconds()-7200+120
for a in 'ACD': m=T.ch==a; T.loc[m,'l']=np.interp(T.u[m],G,M[a])
x=T[T['view']=='x']; print(x.groupby(['run','ch']).l.agg(['min','mean','max']).round(3).to_string())
T['g']=T.run.map({'run_161':'161','run_71':'76','run_75':'76','run_76':'76'})
for g in ('161','76'):
    for ch in ('A' if g=='161' else 'ACD'):
        for Vd,z in T[(T.g==g)&(T.ch==ch)&(T['view']=='x')&T.Vm.between(510,570 if g=='161' else 555)].groupby('Vd'):
            s=z.groupby('Vm').agg(l=('l','mean'),k=('l','size')); 
            if len(s)>2: print(g,ch,Vd,'false slope %.4f per 10 V'%np.polyfit(s.index/10,s.l,1,w=np.sqrt(s.k))[0],s.l.round(3).to_dict())
for ch,v,lo,hi in (('A','xy',[540],[550,560]),('C','xy',[520,530],[540,550,560]),('D','y',[520],[540,550,560])):
    q=T[(T.g=='76')&(T.ch==ch)&(T['view']==v)]; e=q.groupby('Vm').apply(lambda z:np.average(z.eff,weights=z.non),include_groups=False); V=lo[0]; sl=(e[V+10]-e[V])/.35 if ch!='A' else (e[550]-e[530])/.7; pr=T[(T.ch==ch)&T.g.isna()&(T['view']==v)].l.mean(); a,b=q[q.Vm.isin(lo)].l.mean(),q[q.Vm.isin(hi)].l.mean(); print(ch,'d eff/d ln g %.3f; memory low %.3f high %.3f production %.3f; ratio change to the production state %.4f; low and high in same state %.4f'%(sl,a,b,pr,sl*(pr-a)/e[hi].mean(),sl*(b-a)/e[hi].mean()))
