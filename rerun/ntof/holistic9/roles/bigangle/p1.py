"""p1.py -- place (slope from the capsule axis to the track place, + = toward the trigger arm) of the second track, any quality, against Geant4 without a slope cut."""
import pandas as pd,numpy as np
S=dict(A=(-5.7,-12.2),C=(-5.7,-12.2),B=(-12.2,-5.7),D=(-12.2,-5.7)); TO={'DA':('z',1),'DC':('z',-1),'BA':('z',1),'BC':('z',-1),'AB':('x',-1),'AD':('x',1),'CB':('x',-1),'CD':('x',1)}; NR=dict(A=239.6,C=-239.6,B=-239.1,D=239.1)
def st(o,arm,lab2,lat): cn,cl=S[arm]; return (lat-cl)*TO[arm+lab2][1]/abs(NR[arm]-cn)
d=pd.read_parquet('in.parquet'); d=d[~d.pair.isin(['AC','BD'])&(d.t<1e9)]; d=d.sort_values('mv2',ascending=False).drop_duplicates(['f','pid'])
j=pd.read_parquet('j_r2.parquet'); R=pd.read_parquet('../../holistic6/ref6a/cls_mod.parquet'); R=R[R.vax<150]; R['o']=np.where(R.t==R.pair.str[0],R.pair.str[1],R.pair.str[0]); B=np.array([-1.,-.6,-.45,-.3,-.15,0,.15,.3,.45,.6,.8,1.]); print('slope of the place:',B)
for l in ('A>D','C>D','D>A','D>C','B>A','B>C'):
    a,b=l[0],l[2]; z=d[(d.arm1==a)&(d.arm2==b)&d.tok&(d.p0_y2.abs()<200)]; u=st(z,b,a,z['p0_x2'] if b in 'AC' else z['p0_z2']); q=j[j.lab==l]; c=2 if b in 'AC' else 0; nr=q.gz2 if b in 'AC' else q.gx2; T=(q.px2/q.pz2) if b in 'AC' else (q.pz2/q.px2); la=(q.gx2 if b in 'AC' else q.gz2)+T*(NR[b]-nr); us=st(q,b,a,la); v=q.gy2+(q.py2/(q.pz2 if b in 'AC' else q.px2))*(NR[b]-nr); k=v.abs()<200
    sc=R.w[(R.t==a)&(R.o==b)].sum()/q.h[(q.tu2.abs()<.5)&(q.tv2.abs()<.5)].sum(); e=np.histogram(us[k],B,weights=q.h[k])[0]*sc; g=z.good
    print(l,'scale %.4f'%sc); print('  seen any ',np.histogram(u,B)[0],len(z)); print('  seen good',np.histogram(u[g],B)[0]); print('  sim all  ',e.round(1)); s_=pd.Series(np.where(T*0==0,T*TO[b+a][1]*np.sign(NR[b]),0),index=q.index)
    print('  sim |t|<.5',(np.histogram(us[k&(q.tu2.abs()<.5)&(q.tv2.abs()<.5)],B,weights=q.h[k&(q.tu2.abs()<.5)&(q.tv2.abs()<.5)])[0]*sc).round(1))
