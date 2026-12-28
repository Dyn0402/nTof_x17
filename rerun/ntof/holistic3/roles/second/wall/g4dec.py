"""g4dec.py -- Geant4 (room): hard plastic singles 3-7 MeV by place of the capture, and P(wall) there"""
import glob,numpy as np,pandas as pd
d=pd.read_parquet('wall/clu.parquet').drop(columns='tag'); d=d[d.kind!=3]; WM=np.array([40/125,37/122,29/85,40/120]); d['hit']=d.gm.to_numpy()>WM[d.arm]; d['E']=d[['p0','p1']].max(axis=1)
T=[]
for c,p in dict(he='main/he_th',jn='july/jn_th',b4='main/b4_th',w20='wrap/w20_th',no='main/no_th').items():
    f=sorted(glob.glob(f'../room/eos/{p}*tally.csv*')); t=pd.concat([pd.read_csv(x) for x in f[:6]]); t=t.drop_duplicates('vol')[['vol','name','tag','mat']]; t['cfg']=c; T.append(t)
d=d.merge(pd.concat(T),on=['cfg','vol'],how='left'); d.to_parquet('wall/clu2.parquet',index=False); h=d[(d.E>=3)&(d.E<7)]
for c,q in h.groupby('cfg'):
    print(c,'hard',round(q.w.sum(),1),'P %.3f'%(q.w[q.hit].sum()/q.w.sum())); g=q.assign(wh=q.w*q.hit,wt2=q.w**2).groupby(['tag','mat']).agg(w=('w','sum'),wh=('wh','sum'),n=('w','size')).sort_values('w',ascending=False); g['P']=g.wh/g.w; g['share']=g.w/g.w.sum(); print(g.head(16).round(3).to_string())
