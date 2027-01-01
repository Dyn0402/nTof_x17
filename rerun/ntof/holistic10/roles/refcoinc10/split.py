"""split.py -- early / late tracks by |px|: shares of partners (neighbour / opposite; P > .5, > 2; W > .3), and capsule control with the sideband 40-80 mm"""
import sys; sys.path.insert(0,'../coinc10'); import numpy as np,pandas as pd,tdata; from coin import OPP
d=tdata.load(); d['key']=d.arm+d.event_id.astype(str)+'_'+d.ms.round(6).astype(str); d['a']=d.px.abs(); R=pd.read_parquet('../coinc10/tpairs.parquet'); R=R[R.arm!=R.a2]; R['key']=R.arm+R.event_id.astype(str)+'_'+R.ms.round(6).astype(str); u=d.drop_duplicates('key',keep=False).set_index('key'); R=R[R.key.isin(u.index)]; R['px']=u.px.reindex(R.key).to_numpy(); I='ABCD'.index; R['rel']=[int(OPP[I(x)]==I(y)) for x,y in zip(R.arm,R.a2)]; print('unique',len(u),'of',len(d)); acc=(332394+112773+307297+169719)/ (d.win==0).sum(); print('matched fraction early',acc)
for k,g in R.groupby(['arm','kind','a2','ch']): x=g.dt[g.dt.abs()<80]; h,e=np.histogram(x,np.arange(-80,81,2)); s=np.convolve(h,np.ones(4),'same'); c=e[s.argmax()]; R.loc[g.index,'o']=x[(x-c).abs()<10].median()
R['d']=(R.dt-R.o).abs(); on=R.d<9; of=(R.d>100)&(R.d<900); f=18/1600; R['ap']=R.px.abs(); O=[]
tn=pd.read_csv('../coinc10/tn.csv').set_index(['arm','win','off']).n
for w in(0,1):
    for lo,hi in((0,20),(20,40),(40,80),(80,160),(160,400)):
        for a in'AC':
            q=u[(u.win==w)&(u.arm==a)&(u.a>=lo)&(u.a<hi)]; N=len(q)*tn[a,w,int(lo>=40)]/((d.win==w)&(d.arm==a)&(d.off==int(lo>=40))).sum(); m=(R.win==w)&(R.arm==a)&(R.ap>=lo)&(R.ap<hi); r=dict(win='early' if w==0 else 'late',arm=a,lo=lo,hi=hi,N=round(N))
            for nm,s in(('Pnb',(R.kind==0)&(R.rel==0)),('Pnb>2',(R.kind==0)&(R.rel==0)&(R.E>2)),('Pop',(R.kind==0)&(R.rel==1)),('Wnb',(R.kind==1)&(R.rel==0)),('Wop',(R.kind==1)&(R.rel==1))): x,y=(m&s&on).sum(),(m&s&of).sum()*f; r[nm]=100*(x-y)/N; r['e'+nm]=100*(x+y*f)**.5/N
            O.append(r)
O=pd.DataFrame(O); O.to_csv('split.csv',index=False); print(O.round(3).to_string())
