"""hb.py -- tracks from the capsule with a plastic pulse above the captures are 12B only: rate at 4-34 ms / (12B lifetime + constant fitted at 34-74 ms), WITHOUT the early efficiency table = measured efficiency relative to late. Live fraction r4. Energy per bar from scint_cal. -> hb.csv"""
import caps as K,numpy as np,pandas as pd,sys; sys.path.insert(0,'/home/dylan/PycharmProjects/nTof_x17/ntof_calorimetry'); import scint_cal as S
d=pd.read_parquet(K.C+'trk.parquet',columns=['tag','event_id','arm','x_local','tanx','ms','nrun','intensity_e10','trig_this_arm','point_like','q_total','plastic_mv_this_arm']); d=d[(d.arm!='D')&~d.point_like&d.trig_this_arm&(d.intensity_e10>50)&(d.ms>=4)&(d.ms<74)]; O=[]
E=np.r_[4,5,6,8,10,12,16,20,25,34,40,47,55,64,74.]; X=(np.exp(-E[:-1]/K.T)-np.exp(-E[1:]/K.T))*K.T; DT=np.diff(E)
for a in 'AC':
    g=d[d.arm==a]; px=g.x_local-K.ZM*g.tanx; g=g.assign(px=(px-np.median(px[g.ms>40])).abs()).sort_values('q_total',ascending=False).drop_duplicates(['tag','event_id'])
    g['bar']=1+(g.x_local-g.tanx*0>np.median(g.x_local)).astype(int); g['En']=S.plastic_MeV(g.plastic_mv_this_arm.to_numpy(float),f'{a}2')[0] if a=='A' else S.plastic_MeV(g.plastic_mv_this_arm.to_numpy(float),f'{a}1')[0]
    for cl in('par','ded'):
        q=g[((g.intensity_e10>=600)==(cl=='ded'))&(g.px<40)]; t=q.ms.to_numpy(); e=K.EF[(K.EF.arm==a)&(K.EF.cls==cl)]; w=1/K.look(K.LF[K.LF.cls==cl],'lo_ms','live_fraction',t)
        for th in(6,7,7.5,8,8.5,9,9.5,10):
            for h in('all','even','odd'):
                m=(q.En>th).to_numpy()&(True if h=='all' else (q.nrun%2==(h=='odd')).to_numpy()); y=np.histogram(t[m],E,weights=w[m])[0]; v=np.histogram(t[m],E,weights=w[m]**2)[0]+1e-9; u=E[:-1]>=34; A=np.c_[X,DT]; Ci=np.linalg.inv((A[u].T/v[u])@A[u]); p=Ci@(A[u].T/v[u])@y[u]; F=A@p; eF=np.sqrt(((A@Ci)*A).sum(1)); n=np.histogram(t[m],E)[0]
                for i in range(9): c=(E[i]+E[i+1])/2; O.append(dict(arm=a,cls=cl,th=th,half=h,lo=E[i],hi=E[i+1],n=n[i],r=y[i]/F[i],e=np.hypot(v[i]**.5/F[i],y[i]*eF[i]/F[i]**2),table=float(np.where(c<20,K.look(e,'lo','eff',np.array([c]))[0],1.))))
O=pd.DataFrame(O); O.to_csv('../photons/hb.csv',index=False); z=O[(O.half=='all')]
for cl in('par','ded'):
    q=z[z.cls==cl]; print(cl); print(q.assign(s=q.r.map('{:.3f}'.format)+'±'+q.e.map('{:.3f}'.format)).pivot_table(index=['arm','th'],columns='lo',values='s',aggfunc='first').to_string()); print(q[q.th==9].pivot_table(index='arm',columns='lo',values='table').round(3).to_string())
