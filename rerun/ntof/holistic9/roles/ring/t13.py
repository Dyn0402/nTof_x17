from t6 import *
K=['run','event_id','tag']; w['K']=w.run+'_'+w.event_id.astype(str)+w.tag.astype(str)
w['nsec']=w.groupby(['K','arm1','track_id1','arm2']).track_id2.transform('nunique'); w['ntrg']=w.groupby(['K','arm1','arm2','track_id2']).track_id1.transform('nunique')
z=lambda q,a,b:(q.doca<20)&(q.vy.abs()<45)&(q.vax>=a)&(q.vax<b)
print('pairs',len(w),'unique events x arm2',w.drop_duplicates(['K','arm2']).shape[0],'x unordered',w.drop_duplicates('K').shape[0])
print('all: nsec',w.nsec.value_counts().to_dict(),'ntrg',w.ntrg.value_counts().to_dict()); print(w.groupby('arm2').nsec.apply(lambda x:(x>1).mean()).round(3).to_dict(),w.groupby('arm1').ntrg.apply(lambda x:(x>1).mean()).round(3).to_dict())
for a,b in ((0,20),(20,60),(60,150)): q=w[z(w,a,b)]; print(a,b,len(q),'nsec>1',(q.nsec>1).sum(),'ntrg>1',(q.ntrg>1).sum(),'by arm2',q[q.nsec>1].arm2.value_counts().to_dict())
q=w[w.c1.abs()<20]; print('c1<20: |c2| bins nsec>1 share'); print(q.groupby(pd.cut(q.c2.abs(),[0,20,45,100,300])).agg(n=('nsec','size'),multi=('nsec',lambda x:(x>1).sum()),mt=('ntrg',lambda x:(x>1).sum())))
