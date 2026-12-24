"""P(track in the fired arm | wall topology) over ALL triggers: are pair events lost as a whole?"""
import pandas as pd,numpy as np,pyarrow.parquet as pq
W={'A':92.77,'C':129.62,'D':124.64}; K={'A1':38.55,'A2':42.87,'C1':71.22,'C2':68.25,'D1':45.64,'D2':58.01}
D=pd.read_parquet('../trigger/data_alltrig.parquet'); print(D['sub'].iloc[0],D.eventId.iloc[0],D.arm.unique())
nm={0:'A',1:'B',2:'C',3:'D'}; D['a']=D.arm.map(nm); D=D[D.a!='B']
subs=D['sub'].unique(); t=pq.read_table('tracks.parquet',columns=['run','subrun','event_id','arm','g','gated_reco','ms'],filters=[('ms','>=',24.),('gated_reco','=',True)]).to_pandas()
t['sub']=t.run.astype(str)+'_'+t.subrun.astype(str); t=t[t['sub'].isin(subs)]; print('matched subs',t['sub'].nunique(),len(subs))
n=t.groupby(['sub','event_id','arm'],observed=True).agg(ng=('g','sum'),nr=('g','size')).reset_index().rename(columns={'event_id':'eventId','arm':'a'}); n['a']=n.a.astype(str)
D=D.merge(n,on=['sub','eventId','a'],how='left').fillna({'ng':0,'nr':0})
G=np.stack([D[f'g{g}_on']/D.a.map(W) for g in range(4)],1); P=np.maximum(D.p1_on/D.a.map({k[0]:v for k,v in K.items() if k[1]=='1'}),D.p2_on/D.a.map({k[0]:v for k,v in K.items() if k[1]=='2'}))
b=G>=.29; far=(b[:,0]&b[:,2])|(b[:,1]&b[:,3])|(b[:,0]&b[:,3]); ng=b.sum(1); mx=G.max(1)
f=(mx>=.29)&(P>=3.0)
for a in 'ACD':
    s=f&(D.a==a)
    for l,m in(('1 group',ng==1),('adjacent',(ng==2)&~far),('far',far),('1 group >1.5 MIP',(ng==1)&(mx>.72)),('1 group <1.5',(ng==1)&(mx<=.72))):
        q=D[s&m]; print(f'{a} {l:18s} n {len(q):7d} share {100*len(q)/s.sum():6.3f} %  P(>=1 track) {(q.ng>=1).mean():.3f} raw {(q.nr>=1).mean():.3f}  P(>=2) {(q.ng>=2).mean():.4f} raw {(q.nr>=2).mean():.4f}')
