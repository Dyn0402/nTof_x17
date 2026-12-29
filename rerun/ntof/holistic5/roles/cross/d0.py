import sys,os; P2='/media/ucla/work/ntof_pass2/holistic4/pairs2'; sys.path.insert(0,P2); os.chdir(P2)
from lib import *; LIVE=pd.read_csv('live2.csv').live_s.to_numpy()
D=load(); D=D[(D.pair=='AC')&(D.w>=0)&(D.doca<20)&(D.vy.abs()<45)]; o=pd.read_parquet('cache/pairs_off.parquet'); o=o[(o.pair=='AC')&(o.doca<20)&(o.vy.abs()<45)]
for a,b in ((20,60),(60,200),(20,200)):
    c=lambda z:z[(z.vax>=a)&(z.vax<b)&(z.open>129.1)]
    for w in range(3): x=c(D[D.inn&(D.w==w)]).drop_duplicates(['run','sub','pid']); print(a,b,w,'n',len(x),'unrel %.0f'%(len(c(D[D.off&(D.w==w)]))*16/450),'cosm %.0f'%(len(c(o))*LIVE[w]/(52.9*3600)),'trigY',x.trigY.mean().round(3),'pmv2>60',(x.pmv2>60).mean().round(3))
