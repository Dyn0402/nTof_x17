from t1 import *
w=data(); w['vy']=w.Vy+35; w=w[~w.gr]; q=w[w.c1.abs()<20]
print('delay by c2'); 
for l in ('A','C','D','ACD'):
    for a,b in ((0,20),(20,45),(45,100),(100,300)): y=q[q.arm2.isin(list(l))&q.c2.abs().between(a,b)].dl; print(l,a,b,len(y),'mean %.2f+-%.2f median %.2f, >1.5 %.3f'%(y.mean(),y.std()/len(y)**.5,y.median(),(y>1.5).mean()))
print('ms',[ (a,b,np.histogram(q.ms[(q.c2.abs()>=a)&(q.c2.abs()<b)&~(q.lab.str.contains('B'))],[26,36,46,56,66,76])[0].tolist()) for a,b in ((0,45),(45,300))])
f=pd.read_parquet('full.parquet',columns=['id','arm','tr','trk','wall','ke']); x=f[f.tr&f.trk&(f.id<7e8)][['id','arm']]; j=x.merge(f[f.trk][['id','arm','wall','ke']],on='id',suffixes=('1','2')); j=j[(j.arm1!=j.arm2)&~(j.arm1+j.arm2).isin([1,5])]; B=[0,.3,.5,.7,.9,1.1,1.5,2,3,20]
print('Geant4 second tracks in gate by ke',B); print('all',np.histogram(j.ke,B)[0],'with wall>12 mV',np.histogram(j.ke[j.wall],B)[0])
m=pd.read_parquet('mod.parquet'); m['z']=(m.doca<20)&(m.vy.abs()<45)
for a,b in ((0,20),(20,60),(60,150)): k=m.z&m.vax.between(a,b)&(m.kind=='b12'); print(a,b,'ke2 weights',np.histogram(m.ke2[k],B,weights=m.w[k])[0].round(1))
