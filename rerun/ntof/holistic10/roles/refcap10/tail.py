"""tail.py -- how many off-capsule tracks can be capsule electrons? late 12B electrons (34-74 ms) reweighted to the plastic amplitude of the capture tracks that point at the capsule; off/on of the 12B part by amplitude (constant part removed with a two-component time fit per amplitude bin). Capsule part on = fit of |px| shape (12B shape per amplitude + flat)."""
import numpy as np,pandas as pd,sys,os
C4='/media/ucla/work/ntof_pass2/holistic4/captrk/'; os.chdir(C4); sys.path.insert(0,C4); from rates import live,eff
ME='/media/ucla/work/ntof_pass2/holistic10/refcap10/'; T=29.14
d=pd.read_parquet('trk.parquet',columns=['tag','event_id','arm','x_local','tanx','ms','intensity_e10','trig_this_arm','point_like','q_total','t_arr_ns','plastic_mv_this_arm'],filters=[('arm','in',['A','C']),('ms','>',3.)]); d=d[~d.point_like&(d.intensity_e10>50)&d.trig_this_arm&d.t_arr_ns.between(-150,300)]; d['px']=(d.x_local-239.6*d.tanx); R=[]
M=np.array([0,110,150,200,280,400,600,3000.]); B=np.r_[34,40,46,52,58,66,74.]; X=np.c_[T*(np.exp(-B[:-1]/T)-np.exp(-B[1:]/T)),np.diff(B)]
for a in 'AC':
    q=d[d.arm==a].sort_values('q_total',ascending=False,kind='stable').drop_duplicates(['tag','event_id']).copy(); q['px']-=q.px[q.ms.between(40,74)].median(); q['c']=np.where(q.intensity_e10>=600,'ded','par'); q['w']=1.
    for c in('ded','par'): m=(q.c==c).to_numpy(); t=q.ms.to_numpy()[m]; q.loc[m,'w']=1/live(c,t)[0]/np.maximum(eff(a,c,t)[0],1e-3)
    on=q.px.abs()<=40; k=q.plastic_mv_this_arm.to_numpy()
    for i in range(len(M)-1):
        s=(k>=M[i])&(k<M[i+1]); r={}
        for nm,g in(('core',q.px.abs()<=20),('on',on),('off',~on),('side',q.px.abs().between(60,140))):
            y=np.histogram(q.ms[s&g],B,weights=q.w[s&g])[0]; v=np.maximum(np.histogram(q.ms[s&g],B,weights=q.w[s&g]**2)[0],1); A=X/v[:,None]**.5; C=np.linalg.inv(A.T@A); p=C@A.T@(y/v**.5); r[nm]=(p[0],C[0,0]**.5,p[1])
        e=q[s&q.ms.between(8,14)]; cap={}
        kl=T*(np.exp(-8/T)-np.exp(-14/T))
        for nm,g in(('core',e.px.abs()<=20),('off',e.px.abs()>40),('side',e.px.abs().between(60,140))): cap[nm]=e.w[g].sum()-r[nm][0]*kl-r[nm][2]*6
        flat=cap['side']/4; al=(cap['core']-flat)/r['core'][0]      # core 40 mm wide, side 160 mm wide
        R.append(dict(arm=a,lo=M[i],hi=M[i+1],r12=r['off'][0]/r['on'][0],e12=r['off'][0]/r['on'][0]*np.hypot(r['off'][1]/r['off'][0],r['on'][1]/r['on'][0]),n12=r['on'][0],capson=al*r['on'][0],tail=al*r['off'][0],off=cap['off']))
R=pd.DataFrame(R); R.to_csv(ME+'tail.csv',index=False); print(R.round(4).to_string())
for a,g in R[R.lo.between(110,400)].groupby('arm'): print(a,'8-14 ms: off/on 12B plain %.4f, at the amplitudes of capture tracks from the capsule %.4f ; capsule tail / off tracks %.3f'%((g.r12*g.n12).sum()/g.n12.sum(),g['tail'].sum()/g.capson.sum(),g['tail'].sum()/g.off.sum()))
