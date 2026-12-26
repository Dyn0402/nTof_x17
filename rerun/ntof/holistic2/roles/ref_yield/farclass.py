"""farclass.py -- lifetime and plastic energy of late own-trigger tracks by the horizontal miss s of the capsule axis (A, C, D; stage3_r4, run >= 84), cosmics from the beam-off runs' shape via the time fit (constant term free); and the same energy spectra for Geant4 12B born in capsule, plastic, chamber. -> farclass.csv, farspec.csv"""
import numpy as np,pandas as pd,pyarrow.dataset as ds; from scipy.optimize import curve_fit
from sept26_prelim_analysis import pass1_tracks as P1,capsule_tof as CT; from ntof_calorimetry import scint_cal as S
f=ds.field; C=['run','gated','x_t0','y_t0','p0_x','p0_y','p0_z','d_x','d_y','d_z','t_since_flash_ns','trig_this_arm','plastic_mv_this_arm','x_local','tanx','wall_mv_this_arm','corner_fake','low_charge','point_like','n_wall_arms']; R=[r for r in sorted({'_'.join(x.stem.split('_')[1:3]) for x in P1.files()}) if int(r[4:])>=84]
L=pd.read_csv('../far/live.csv'); e=np.r_[L.lo,74.]; T=L.live_s.to_numpy(); m=(e[1:]+e[:-1])/2; CL=((0,30),(60,100),(100,160),(160,400)); O=[]; EB=np.array([3.3,4,5,6,7,8,9,10,11,13]); SP={}
FOOT=dict(A=16.35,C=17.3,D=15.5); PX=dict(A=-15,C=-15,D=-8)
for a in 'ACD':
    d=pd.concat([P1.read(C,arms=(a,),runs=[r],filter=(f('t_since_flash_ns')>=27e6)&(f('t_since_flash_ns')<74e6)&(f('gated')==True)&(f('trig_this_arm')==True)) for r in R],ignore_index=True)
    d=d[~d.corner_fake.fillna(False).astype(bool)&~d.low_charge.fillna(False).astype(bool)&~d.point_like.fillna(False).astype(bool)]; c,n=CT.VIEW[a]; t=-d['p0_'+n]/d['d_'+n]; s=d['p0_'+c]+t*d['d_'+c]; d['s']=s-s.median(); d['ms']=d.t_since_flash_ns/1e6; xp=d.x_local-199.3 if False else d['p0_'+c]; d['y']=d.p0_y+t*d.d_y
    bar=np.where(d.plastic_mv_this_arm.notna(),1,1); d['E']=S.plastic_MeV(d.plastic_mv_this_arm.to_numpy(),a+'1')[0] if isinstance(S.plastic_MeV(1.,a+'1'),tuple) else S.plastic_MeV(d.plastic_mv_this_arm.to_numpy(),a+'1')
    for lo,h in CL:
        q=d[d.s.abs().between(lo,h)]; H=np.histogram(q.ms,e)[0]; u=(m>34); y,er=H[u]/T[u],np.sqrt(np.maximum(H[u],1))/T[u]; g=lambda t,A,tau,b:A*np.exp(-t/tau)+b
        # cosmic constant from the E > 14 MeV free region is weak: fix it from far's beam-off count
        off=pd.read_parquet(f'../far/cache/off_trk_{a}.parquet'); b=(off.s.abs().between(lo,h)).sum()/(300.6*633)*dict(A=.74,C=.78,D=.77)[a]; p,cv=curve_fit(lambda t,A,tau:g(t,A,tau,b),m[u],y,p0=(y[0]*2,29),sigma=er,absolute_sigma=True); chi=(((y-g(m[u],p[0],p[1],b))/er)**2).sum(); k=q[q.ms>35]; h_=np.histogram(k.E,EB)[0]; SP[a,lo]=h_; O.append(dict(arm=a,s=f'{lo}-{h}',n=len(q),tau=p[1],e_tau=cv[1,1]**.5,chi2=chi,ndf=u.sum()-2,cosmic_share=b*T[m>34].sum()/H[m>34].sum(),E50=k.E.median(),above9=(k.E>9).mean(),above13=(k.E>13).mean()))
D=pd.DataFrame(O); print(D.round(3).to_string()); D.to_csv('farclass.csv',index=False)
G='../geant/tables/'; W=[]
for nm in('caps','plastic','chamber'):
    a=pd.read_parquet(G+f'arms_{nm}.parquet',columns=['event','arm','wall_max','plas_max']); t=pd.read_parquet(G+f'tracks_{nm}.parquet',columns=['event','arm','full','u','w','tu','tv']); t=t[t.full&(t.tu.abs()<.5)&(t.tv.abs()<.5)].merge(a[(a.wall_max>.285)&(a.plas_max>3.3)],on=['event','arm']); F={0:15.5,1:15.75,2:16.35,3:17.3}; x=t.u+t.tu*(35.1-t.w)-t.arm.map(F)-t.tu*239.6; t['s']=x-(x.median() if nm=='caps' else 0)
    for lo,h in CL: q=t[t.s.abs().between(lo,h)]; W.append(dict(born=nm,s=f'{lo}-{h}',n=len(q),E50=q.plas_max.median(),above9=(q.plas_max>9).mean()))
W=pd.DataFrame(W); print(W.round(3).to_string()); W.to_csv('farclass_g4.csv',index=False)
