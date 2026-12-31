import pandas as pd,numpy as np; pd.set_option('display.width',220); pd.set_option('display.max_columns',40)
d=pd.read_parquet('in.parquet'); d['lab']=d.arm1+'>'+d.arm2; B=[0,20,60,100,150,200,250,350]; nb=~d.pair.isin(['AC','BD'])
g=d[d.good&d.tok&d.near].drop_duplicates(['f','pid']); g['r']=pd.cut(g.vax,B,right=False); n=g[~g.pair.isin(['AC','BD'])]; print(pd.crosstab(n.lab,n.r,margins=True)); a=g[(g.pair=='AC')&(g.vax<20)]; print('AC <20:',len(a),a.open.between(129.1,164.5).sum(),(a.open>164.5).sum())
# miss2: line of trigger track to place of track 2 in its gap; miss1: line of track 2 to place of track 1
n=n[n.vax<350]; print('miss2 (line 1 to the track place in arm 2) < 15 mm'); print(pd.crosstab(n.lab,[n.r,n.miss2<15]).to_string()); print('miss1'); print(pd.crosstab(n.lab,[n.r,n.miss1<15]).to_string())
f=n[(n.vax>=150)]; k=(f.miss2<25)|(f.miss1<25); print('150-350: miss either < 15, 25, 40:',[int(((f.miss2<x)|(f.miss1<x)).sum()) for x in (15,25,40)],'of',len(f))
for lo,hi in ((0,60),(60,100),(100,150),(150,200),(200,250),(250,350)):
    q=n[(n.vax>=lo)&(n.vax<hi)]; m=q[['miss1','miss2']].min(axis=1); w=np.where(q.miss2<=q.miss1,q.gt2.abs(),q.gt1.abs()); print(lo,hi,len(q),'min miss hist 0-10-20-30-40-60-100-:',np.histogram(m,[0,10,20,30,40,60,100,1e4])[0],'median slope of the line in the other chamber (miss<30): %.2f'%(np.median(w[m<30]) if (m<30).any() else np.nan))
