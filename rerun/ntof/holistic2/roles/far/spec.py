"""spec.py -- late crossers with both plastics (25-74 ms): plastic energy in the entry and the exit arm, cosmics subtracted; and share of late own-arm triggers with a gated track, by run half.  -> spec.csv, trk_frac.csv"""
import numpy as np,pandas as pd,json,glob
K=dict(A=(38.55,42.87),B=(75.,57.),C=(71.22,68.25),D=(45.64,58.01)); Z0={'AC':14.22,'BD':-12.42}; WE=dict(A=28.5,B=36.7,C=40.,D=40.7); PE=dict(A=119.6,B=141.8,C=159.6,D=136.6)
F=json.load(open('/home/dylan/PycharmProjects/nTof_x17/mx_july_beam_qa/calib/adc_to_mv_run224524.json'))['factors']; fw={a:np.array([F['WAL'+a][str(i)] for i in range(1,9)]).reshape(4,2).mean(1) for a in 'ABCD'}; fp={a:np.mean([F['PSS'+a]['1'],F['PSS'+a]['2']]) for a in 'ABCD'}
LT=pd.read_csv('live.csv').live_s.sum(); TO=35355*.0785; bn=np.array([.65,1.5,2.5,3.5,4.5,5.5,6.5,8,10,14.]); R=[]
for p in('AC','BD'):
    a,b=p; km={x:np.mean(K[x]) for x in p}
    def pick(w0,w1,p0,p1,T):
        own=((w0>WE[a])&(p0>PE[a]))|((w1>WE[b])&(p1>PE[b])); return own&(w0>22)&(w1>28)&(p0>.65*km[a])&(p1>.65*km[b])&((T.abs()-2.25).abs()<2)
    d=pd.read_parquet(f'cache/fl_{p}.parquet'); d=d[d.t_ns<74e6]; T=d.dw-Z0[p]; k=pick(d.wmv0,d.wmv1,d.pmv0,d.pmv1,T); d,T=d[k],T[k]
    o=pd.read_parquet(f'cache/off_{p}.parquet'); w0,w1=2*o.aa0*fw[a][o.g0],2*o.aa1*fw[b][o.g1]; q0,q1=o.pa0*fp[a],o.pa1*fp[b]; ko=pick(w0,w1,q0,q1,o.z); sc=LT/TO*.93
    for arm,e,eo in((a,d.pmv0/km[a],(q0/km[a])[ko]),(b,d.pmv1/km[b],(q1/km[b])[ko])):
        ent=(T<0) if arm==a else (T>0); eno=(o.z[ko]<0) if arm==a else (o.z[ko]>0)
        for nm,m,mo in(('entry',ent,eno),('exit',~ent,~eno)):
            h=np.histogram(e[m],bn)[0]; c=np.histogram(eo[mo],bn)[0]
            for i in range(len(h)): R.append(dict(pair=p,arm=arm,side=nm,lo=bn[i],hi=bn[i+1],net=h[i]-sc*c[i],e=np.hypot(h[i]**.5,sc*max(c[i],1)**.5)))
R=pd.DataFrame(R); R.to_csv('spec.csv',index=False); print(R.pivot_table(index=['arm','side'],columns='lo',values='net').round(0).to_string())
ow=pd.read_csv('cache/own_trg.csv'); O=[]
for a in 'ACD':
    d=pd.read_parquet(f'cache/base_{a}.parquet',columns=['own','ms','run','trg_arm','tag','event_id']); d=d[d.own].drop_duplicates(['tag','event_id'])
    for h in(0,1):
        for ms,(l,u) in {'25-40':(25,40),'40-74':(40,74)}.items(): n=ow[(ow.arm==a)&(ow.ms==ms)&((ow.run//2)%2==h)].n.sum(); m=(d.ms.between(l,u)&((d.run//2)%2==h)).sum(); O.append(dict(arm=a,half=h,ms=ms,tracks=m,own=n,frac=m/n))
O=pd.DataFrame(O); O.to_csv('trk_frac.csv',index=False); print(O.to_string()); print(ow.groupby(['arm','ms']).n.sum())
