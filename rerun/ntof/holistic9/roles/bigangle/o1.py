"""o1.py -- horizontal projection only: where do the two lines cross, measured along the trigger arm's normal (0 = capsule, 245 = strips of the trigger chamber), and along the second arm's normal."""
import pandas as pd,numpy as np
r=pd.read_parquet('rest.parquet'); R=pd.read_parquet('mod_all.parquet'); CAP=np.array([-12.2,-35.,-5.7]); N=dict(A=(2,1),C=(2,-1),D=(0,1),B=(0,-1))
P1,D1,P2,D2=[r[[f'{c}_{x}{i}' for x in 'xyz']].to_numpy(float) for i in '12' for c in ('p0','d')]; a,b,c,d=P1[:,[0,2]],D1[:,[0,2]],P2[:,[0,2]],D2[:,[0,2]]
den=b[:,0]*d[:,1]-b[:,1]*d[:,0]; w=c-a; s=(w[:,0]*d[:,1]-w[:,1]*d[:,0])/den; X=a+s[:,None]*b; Y1=P1[:,1]+s*D1[:,1]; t=((X-c)*d).sum(1)/(d*d).sum(1); Y2=P2[:,1]+t*D2[:,1]
k=np.arange(len(r)); n1=np.array([N[q] for q in r.arm1]); n2=np.array([N[q] for q in r.arm2]); C=CAP[[0,2]]; r['a1']=(X[k,n1[:,0]//2]-C[n1[:,0]//2])*n1[:,1]; r['a2']=(X[k,n2[:,0]//2]-C[n2[:,0]//2])*n2[:,1]; r['dyx']=Y2-Y1
B=[-1e9,-100,-50,-25,0,25,50,75,100,150,200,250,300,1e9]
for l in ('A>D','C>D','D>A','D>C','B>A','B>C'): z=r[r.lab==l]; print(l,'along trigger normal',np.histogram(z.a1,B)[0],'along second normal',np.histogram(z.a2,B)[0])
z=r[(r.a1>40)&(r.a1<200)]; print('height difference at the crossing',np.histogram(z.dyx,np.arange(-200,201,25))[0]); z=r[(r.a1.abs()<30)&(r.a2.abs()<30)]; print('  near the capsule',np.histogram(z.dyx,np.arange(-200,201,25))[0]); r.to_parquet('rest2.parquet')
