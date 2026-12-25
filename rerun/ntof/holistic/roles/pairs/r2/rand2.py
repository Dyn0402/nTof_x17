import pandas as pd,numpy as np
R=pd.read_parquet('r2/rand_tracks.parquet'); N=pd.read_csv('r2/rand_n.csv').groupby(['K','trg']).n.sum(); E=np.array([-600,-450,-300,-240,-160,-80,-40,0,40,80,160,240,320,400,480,560,640,760]); S=pd.read_parquet('r2/pairs_tb_beam.parquet'); S=S[(S.n==1)&(S.ms>=25)]
for a in 'AC':
    s=S[S.arm==a].tb; print(a,'single triggered tb pct',s.quantile([.05,.16,.5,.84,.95]).round(0).tolist())
    for t in 'ABCD':
        if t==a: continue
        r=R[(R.arm==a)&(R.a==t)]; n=N[a,t]; h=np.histogram(r.tb,E)[0]; print(a,'trg',t,'n',n,'tracks %.3f %%'%(100*len(r)/n),'per 100ns 1e-5:',(h/n/np.diff(E)*1e7).round(1))
    r=R[(R.arm==a)&~R.a.isin(['A','C'])]; n=sum(N[a,t] for t in 'BD')
    for l,h in ((25,32),(32,42),(42,55),(55,75)): q=r[r.ms.between(l,h)]; print('  ms',l,h,'tracks',len(q),'tb>240:',(q.tb.between(240,560)).sum(),'tb |.|<120',(q.tb.abs()<120).sum())
    f=r.tb.between(200,560).sum(); print('flat density per 100 ns: %.2f +- %.2f e-5; tracks with tb in window all: %.4f %%'%(f/n/3.6*1e5,f**.5/n/3.6*1e5,100*len(r)/n), 'charge pct random',r[r.tb.between(200,560)].q_total.quantile([.1,.5,.9]).round(0).tolist(),'prompt',r[r.tb.abs()<80].q_total.quantile([.1,.5,.9]).round(0).tolist())
print(E)
