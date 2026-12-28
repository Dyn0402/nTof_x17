import os,sys; from ana import *
F=[]
for D_,sub,rx in(('eos/main','condor/main.sub',''),('eos/wrap','condor/wrap.sub','')):
    for t,j in jobs([sub]).items():
        if j['target']=='3he' and os.path.exists(f'{D_}/{t}_clu.root'): F.append(clu(f'{D_}/{t}_clu.root'))
d=pd.concat(F); d=d[d.kind!=3]; print(d.columns.tolist()); print(d.kind.value_counts().to_dict())
r=np.sqrt(d.x**2+d.y**2+d.z**2)/10; pm=d[['p0','p1']].max(axis=1)
WM=np.array([40/125,37/122,29/85,40/120])[d.arm]
for lab,q in(('capsule Al (r<8, Z13)',(r<8)&(d.Z==13)),('Al 25-40 cm',(r>25)&(r<40)&(d.Z==13)),('any <8',r<8)):
    for a,b in((3,3.6),(3.6,4.4),(4.4,5.2),(5.2,6.4)):
        k=q&(pm>=a)&(pm<b); n=k.sum(); p=(k&(d.gm>WM)).sum(); print(lab,a,b,n,round(p/max(n,1),3),'+-',round((p+1)**.5/max(n,1),3),end=' | ')
    print()
