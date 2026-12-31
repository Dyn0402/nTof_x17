import pandas as pd,numpy as np; pd.set_option('display.width',220)
r=pd.read_parquet('rest.parquet'); j=pd.read_parquet('j_r2.parquet'); R=pd.read_parquet('mod_all.parquet'); e=R.groupby(R.t+'>'+R.o).w.sum(); CAP=np.array([-12.2,-35.,-5.7]); NR=dict(A=239.6,C=-239.6,B=-239.1,D=239.1); L=np.array(list('DBAC'))
def pl(q,i):
    ax=np.isin(L[q['arm'+i]],('A','C')); G=q[[f'g{x}{i}' for x in 'xyz']].to_numpy(float); P=q[[f'p{x}{i}' for x in 'xyz']].to_numpy(float); n=np.where(ax,2,0); k=np.arange(len(q)); t=np.array([NR[a] for a in L[q['arm'+i]]]); lam=(t-G[k,n])/P[k,n]; return G+lam[:,None]*P
def ang(a,b): a=a-CAP;b=b-CAP; f=np.degrees(np.arccos((a[:,[0,2]]*b[:,[0,2]]).sum(1)/np.linalg.norm(a[:,[0,2]],axis=1)/np.linalg.norm(b[:,[0,2]],axis=1))); return f
S1,S2=pl(j,'1'),pl(j,'2'); D1,D2=[r[[f'p0_{x}{i}' for x in 'xyz']].to_numpy(float) for i in '12']; j['phi']=ang(S1,S2); r['phi']=ang(D1,D2); j['dy']=S2[:,1]-S1[:,1]; r['dy']=D2[:,1]-D1[:,1]; j['y2']=S2[:,1]; r['yy2']=D2[:,1]; j['y1']=S1[:,1]; r['yy1']=D1[:,1]
g=(j.tu2.abs()<.5)&(j.tv2.abs()<.5); sc=(e/j[g].groupby('lab').h.sum()); j['w']=j.h*j.lab.map(sc); j['g']=g; ok=lambda z,y:(y.abs()<200)
B=[0,15,25,35,45,55,65,75,90,110,130,180]
print('angle about the capsule axis from places',B)
for l in ('A>D','C>D','D>A','D>C','B>A','B>C','A>B','C>B'): 
    a=r[r.lab==l]; b=j[(j.lab==l)]; print(l,np.histogram(a.phi,B)[0],'| in gate',np.histogram(b.phi[b.g],B,weights=b.w[b.g])[0].round(0),'| all slopes',np.histogram(b.phi,B,weights=b.w)[0].round(0))
Y=[-200,-150,-100,-50,0,50,100,150,200]
for n,l in (('X>D',('A>D','C>D')),('D>X',('D>A','D>C'))):
    a=r[r.lab.isin(l)]; b=j[j.lab.isin(l)]
    for c,cs in (('yy2','y2'),('yy1','y1'),('dy','dy')): print(n,c,np.histogram(a[c],Y)[0],'| in gate',np.histogram(b[cs][b.g],Y,weights=b.w[b.g])[0].round(0),'| all',np.histogram(b[cs],Y,weights=b.w)[0].round(0))
r.to_parquet('rest.parquet'); j.to_parquet('jw.parquet')
