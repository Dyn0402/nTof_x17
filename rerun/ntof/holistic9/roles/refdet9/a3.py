"""a3: own time method with own event mixing (time of own single x time of silent-arm track)"""
import pandas as pd,numpy as np
D=pd.read_parquet('cl/early_tracks.parquet'); D=D[D.ms>=8]; D['pl']=D.point_like.fillna(False).astype(bool); E=[8,10,12,25,40,76]; rng=np.random.default_rng(4); X={'A':(1.2839,.2353),'C':(1.0512,.1454)}; R={}
for a in 'AC':
    g=D[(D.arm==a)&D.own]; N=np.histogram(g.drop_duplicates(['tag','event_id']).ms,E)[0]; g=g[~g.pl]; n=g.groupby(['tag','event_id']).ms.transform('size'); p=g[n==2].sort_values(['tag','event_id']); t=p.t_arr_ns.to_numpy().reshape(-1,2); ms=p.ms.to_numpy()[::2]; dt=abs(t[:,0]-t[:,1]); one=g[n==1].t_arr_ns.dropna().to_numpy(); si=D[(D.arm==a)&~D.own&~D.pl&(D.ms<14)].t_arr_ns.dropna().to_numpy(); m=abs(rng.choice(one,400000)-rng.choice(si,400000)); tot=np.histogram(ms,E)[0]/N
    for W,s0,s1 in ((120,240,480),(100,300,600),(150,240,480),(120,360,700),(80,240,480)):
        q=(m<W).mean()/((m>s0)&(m<s1)).mean(); c=np.histogram(ms[dt<W],E)[0]; s=np.histogram(ms[(dt>s0)&(dt<s1)],E)[0]; r=(c-q*s)/N; e=np.sqrt(c+q*q*s)/N
        R[a,W,s0]=(r/r[4],e/r[4]); print(a,W,s0,s1,'q %.2f'%q,'early/late',(r/r[4]).round(2),(e/r[4]).round(2))
for k in [k for k in R if k[0]=='A']:
    f=lambda a:{'A':.283,'C':.339}[a]; kk=('C',)+k[1:]; A,C=R[k][0][0]*f('A'),R[kk][0][0]*f('C'); print(k[1:],'8-10 ms A %.2f C %.2f C-A %.2f +- %.2f'%(A,C,C-A,np.hypot(R[k][1][0]*f('A'),R[kk][1][0]*f('C'))))
e2=pd.read_csv('../close2/early2.csv'); print(e2[['arm','lo','hi','real_silent','real_time','e_time']].round(3).to_string())
