"""data.py -- own count of off-capsule tracks, A and C, 3-16 ms per 7e12 p. trigger of the own arm, |tan|<.5, best track per event and arm, px at the capsule plane relative to its late median.
unrelated: (a) sideband 300-600 ns, (b) sideband -600..-150 ns if filled, (c) tracks in triggers in which the own arm did NOT fire, same window. late part: fit A exp(-t/29.14)+c in 34-74 ms.  tail: off/on of 12B with 40 mm, in finer px bins"""
import numpy as np,pandas as pd,sys
C4='/media/ucla/work/ntof_pass2/holistic4/captrk/'; import os; os.chdir(C4); sys.path.insert(0,C4); from rates import live,eff
ME='/media/ucla/work/ntof_pass2/holistic10/refcap10/'; T=29.14
d=pd.read_parquet('trk.parquet',columns=['tag','event_id','arm','x_local','y_local','tanx','tany','ms','nrun','intensity_e10','trig_this_arm','trig_A','trig_B','trig_C','trig_D','point_like','q_total','t_arr_ns','hv_ok','wall_mv_this_arm','plastic_mv_this_arm'],filters=[('arm','in',['A','C']),('ms','>',3.)])
d=d[~d.point_like&(d.intensity_e10>50)]; print('max tan',d.tanx.abs().max(),d.tany.abs().max(),'hv_ok',d.hv_ok.mean(),'t_arr nan',d.t_arr_ns.isna().mean()); print('t_arr quantiles',d.t_arr_ns.quantile([.001,.01,.1,.5,.9,.99,.999]).to_dict())
d['cl']=np.where(d.intensity_e10>=600,'ded','par'); den=pd.read_csv('den.csv'); PR=lambda a,c:den[(den.arm==a)&(den.cls==c)].drop_duplicates('odd').protons.sum()/7e12
d['px']=d.x_local-239.6*d.tanx; B=np.r_[3,4,5,6,7,8,9,10,11,12,13,14,16,18,20,24,28,34,40,46,52,58,66,74.]; dt=np.diff(B); X=T*(np.exp(-B[:-1]/T)-np.exp(-B[1:]/T))/dt; O=[]; PB=np.array([0,10,20,30,40,60,80,120,160,240,330])
for a in 'AC':
    q=d[d.arm==a].sort_values('q_total',ascending=False,kind='stable').drop_duplicates(['tag','event_id']).copy(); m=q.trig_this_arm&q.ms.between(40,74); q['px']-=q.px[m].median()
    for c in('ded','par'):
        z=q[q.cl==c].copy(); ms=z.ms.to_numpy(); z['w']=1/live(c,ms)[0]/np.maximum(eff(a,c,ms)[0],1e-3); P=PR(a,c); own=z[z.trig_this_arm]; oth=z[~z.trig_this_arm]
        ar=np.histogram(own.t_arr_ns[own.ms.between(8,16)&(own.px.abs()>40)],np.arange(-900,901,150))[0]; print(a,c,'pulses',round(P),'arrival, off, 8-16 ms, 150 ns bins from -900:',ar)
        for sel,s in [('on',own.px.abs()<=40),('off',own.px.abs()>40)]+[(f'b{PB[k]}',own.px.abs().between(PB[k],PB[k+1])) for k in range(len(PB)-1)]:
            o=own[s]; H=lambda k,p=1:np.histogram(o.ms[k],B,weights=o.w[k]**p)[0]; it=o.t_arr_ns.between(-150,300); s1=o.t_arr_ns.between(300,600); s2=o.t_arr_ns.between(-600,-150)
            r=H(it)/P/dt; u=1.5*H(s1)/P/dt; u2=H(s2)/P/dt; y=r-u; v=(H(it,2)+2.25*H(s1,2))/P**2/dt**2; L=B[:-1]>=34; A=np.c_[X,np.ones(len(X))]/v[:,None]**.5; Ci=np.linalg.inv(A[L].T@A[L]); p=Ci@A[L].T@(y[L]/v[L]**.5); lt=np.c_[X,np.ones(len(X))]@p
            for i in range(len(dt)): O.append(dict(arm=a,cl=c,sel=sel,lo=B[i],hi=B[i+1],raw=r[i]*dt[i],un=u[i]*dt[i],un2=u2[i]*dt[i],late=lt[i]*dt[i],cap=(y[i]-lt[i])*dt[i],v=v[i]*dt[i]**2,b12=p[0],eb=Ci[0,0]**.5,c0=p[1]))
O=pd.DataFrame(O); O.to_csv(ME+'data.csv',index=False)
def comb(q,k='cap'):                         # parasitic before 8 ms, both after (weights 1/v)
    s=0
    for l,g in q.groupby('lo'):
        g=g[g.cl=='par'] if l<8 else g; w=1/g.v; s+=(g[k]*w).sum()/w.sum()
    return s
E_=O[(O.lo>=3)&(O.hi<=16)]
for a in 'AC':
    for s in('on','off'): q=E_[(E_.arm==a)&(E_.sel==s)]; print(a,s,{k:round(comb(q,k),3) for k in('raw','un','un2','late','cap')})
    b=O[(O.arm==a)].drop_duplicates(['cl','sel']).set_index(['cl','sel']); print(a,'12B off/on ded %.4f +- %.4f par %.4f +- %.4f'%sum(((b.b12[c,'off']/b.b12[c,'on'],b.b12[c,'off']/b.b12[c,'on']*np.hypot(b.eb[c,'off']/b.b12[c,'off'],b.eb[c,'on']/b.b12[c,'on'])) for c in('ded','par')),()))
    for s in [f'b{x}' for x in PB[:-1]]: q=E_[(E_.arm==a)&(E_.sel==s)]; print('   |px| from',s,'capture part %.3f'%comb(q),'12B amplitude (par) %.4f'%b.b12['par',s])
for c in('ded','par'): print(c,'8-16 ms A+C off',E_[(E_.lo>=8)&(E_.cl==c)&(E_.sel=='off')].cap.sum())
for l in B[:-1]:
    if l<34: q=O[(O.lo==l)&(O.cl=='par')].pivot_table(index='arm',columns='sel',values='cap'); print(l,'off/on capture part A %.2f C %.2f'%tuple(q.off/q.on),'on',q.on.round(4).tolist())
