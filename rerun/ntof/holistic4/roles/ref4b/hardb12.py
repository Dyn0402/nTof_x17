"""hardb12.py -- is the 12B part before 25 ms known? Capsule tracks of A and C with the largest plastic pulses (top x % of the tracks after 40 ms: above the 27Al photons) must follow 12B + constant. Rate / late fit (34-74 ms) = efficiency x live time errors + leak of captures. -> hardb12.csv"""
import caps as K,numpy as np,pandas as pd
E,X,DT=K.E,K.X,K.DT; d=pd.read_parquet(K.C+'trk.parquet',columns=['tag','event_id','arm','x_local','tanx','ms','nrun','intensity_e10','trig_this_arm','point_like','q_total','plastic_mv_this_arm']); d=d[(d.arm!='D')&~d.point_like&d.trig_this_arm&(d.intensity_e10>50)&(d.ms>=8)&(d.ms<74)]; O=[]
for a in 'AC':
    g=d[d.arm==a]; px=g.x_local-K.ZM*g.tanx; g=g.assign(px=(px-np.median(px[g.ms>40])).abs()).sort_values('q_total',ascending=False).drop_duplicates(['tag','event_id'])
    for cl in('ded','par'):
        q=g[(g.intensity_e10>=600)==(cl=='ded')]; t=q.ms.to_numpy(); e=K.EF[(K.EF.arm==a)&(K.EF.cls==cl)]; w=1/K.look(K.LF[K.LF.cls==cl],'lo_ms','live_fraction',t)/np.where(t<20,K.look(e,'lo','eff',t),1.); L=q.ms>40; mv=q.plastic_mv_this_arm.to_numpy()
        for top in(100,10,5,2,1):
            for h in('all','even','odd'):
                c=np.nanpercentile(mv[L&(q.px<40)],100-top); m=(q.px<40).to_numpy()&(mv>=c)&(True if h=='all' else (q.nrun%2==(h=='odd')).to_numpy()); y=np.histogram(t[m],E,weights=w[m])[0]; v=np.histogram(t[m],E,weights=w[m]**2)[0]+1e-9; u=E[:-1]>=34; A=np.c_[X,DT]; Ci=np.linalg.inv((A[u].T/v[u])@A[u]); p=Ci@(A[u].T/v[u])@y[u]; F=A@p; eF=np.sqrt(((A@Ci)*A).sum(1))
                for i in range(4,11): O.append(dict(arm=a,cls=cl,top=top,half=h,lo=E[i],hi=E[i+1],mv=c,r=y[i]/F[i],e=np.hypot(v[i]**.5/F[i],y[i]*eF[i]/F[i]**2)))
O=pd.DataFrame(O); O.to_csv('hardb12.csv',index=False); z=O[O.half=='all']
print(z.pivot_table(index=['arm','cls','top','mv'],columns='lo',values='r').round(3).to_string()); print(z.pivot_table(index=['arm','cls','top'],columns='lo',values='e').round(3).to_string())
for top in(5,2,1): 
    s=z[z.top==top].groupby('lo').apply(lambda q:pd.Series(dict(m=(q.r/q.e**2).sum()/(1/q.e**2).sum(),e=(1/q.e**2).sum()**-.5,chi=(((q.r-(q.r/q.e**2).sum()/(1/q.e**2).sum())/q.e)**2).sum())),include_groups=False); print('top',top,'%',s.round(3).T.to_string())
