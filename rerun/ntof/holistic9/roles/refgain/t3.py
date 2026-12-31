from fit import *
bad=(abs(E.iso-10)>.2)|(E.flow<7); print('gas off nominal from-to',pd.to_datetime(U[bad][[0,-1]],unit='s') if bad.any() else None,'in the data span',((U[bad]>S.u.min())&(U[bad]<S.u.max())).sum(),'min')
for a in 'ACD':
    v=E[a+'_rs_vmon'].values; off=v<np.median(v)-5; last=pd.Series(np.where(off,U,np.nan)).ffill().values; E['age_'+a]=np.nan_to_num((U-last)/3600,nan=200.)
    E['tr']=(U-1785.7e6)/864e3
    d=pd.Series(off).astype(int).diff()==1; print(a,'HV interruptions',d.sum(),'times',[pd.Timestamp(x,unit='s').strftime('%d %Hh') for x in U[d]][:20])
h=U/3600; E['s24']=np.sin(2*np.pi*h/24); E['c24']=np.cos(2*np.pi*h/24); E['To24']=E.To.ewm(span=720).mean(); E['dT']=E.Tm2-E.Tm.ewm(span=720).mean()
for smp in ('mu','late','both'):
  for a in 'ACD':
    q=S[(S.arm==a)&((S.cos==True) if smp=='mu' else (S.cos==False) if smp=='late' else True)]; q=q[(q.u<1786.35e6)]; w=1/q.e.values; y=q.r.values; M1=design(q,['P','Tm2']); c,x1=lsq(M1,y,w)
    full=['P','Tm2','To','To24','H','Hf','He','dT','s24','c24','tr']; Mf=design(q,full); best=(1e18,)
    for t in (.3,.7,1.5,3,6,12,24):   # HV-ramp age
        c,x=lsq(np.c_[Mf,np.exp(-np.interp(q.u,U,E['age_'+a])/t)],y,w); best=min(best,(x,t,round(c[-1],3)))
    st=min((lsq(np.c_[Mf,q.u>s],y,w)[1],s) for s in np.arange(U[600],U[-600],10800)) # gas step
    b=scan(q,M1,I0); bf=scan(q,Mf,I0)
    print(f'{smp:5s}{a} n {len(q)} P,T {x1:.0f} | 11 env {lsq(Mf,y,w)[1]:.0f}, +HV age {best[0]:.0f} (tau {best[1]} amp {best[2]}), +step {st[0]:.0f} | P,T+protons {b[0]:.0f} k {b[1]} T {b[2]} A {-b[3][-1]:.3f} | 11 env+protons {bf[0]:.0f} k {bf[1]} T {bf[2]} A {-bf[3][-1]:.3f}')
