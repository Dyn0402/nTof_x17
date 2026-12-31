import pandas as pd,numpy as np
d=pd.read_parquet('in.parquet').sort_values('mv2',ascending=False).drop_duplicates(['f','pid']); G=d[['f','pid','g1','g2']]; r=pd.read_parquet('rest2.parquet').drop(columns=['g1','g2'],errors='ignore').merge(G,on=['f','pid']); ix=lambda a,g:np.array(['ABCD'.index(x) for x in a])*4+g.to_numpy(int)
def fit(z):
    n=len(z); M=np.zeros((n+4,16)); M[np.arange(n),ix(z.arm2,z.g2)]+=1; M[np.arange(n),ix(z.arm1,z.g1)]-=1; y=np.r_[z.late.to_numpy(),np.zeros(4)]; w=np.ones(n+4)
    for q in range(4): M[n+q,q*4:q*4+4]=.3
    for _ in range(8): c=np.linalg.lstsq(M*w[:,None],y*w,rcond=None)[0]; e=y-M@c; w=1/np.sqrt(1+(e/1.)**2)
    C=np.linalg.pinv((M*w[:,None]).T@(M*w[:,None])); return c,np.sqrt(np.diag(C))
nr=(r.doca<30)&(r.vax<80); c,e=fit(r[nr]); print('zeros (A,B,C,D x group 0-3)'); print(c.reshape(4,4).round(2)); print(e.reshape(4,4).round(2)); cor=lambda z,c:z.late-(c[ix(z.arm2,z.g2)]-c[ix(z.arm1,z.g1)]); 
# cross-check inside: even/odd
B=np.arange(-4.5,7.6,1.); r['dl']=cor(r,c)
def sh(nm,k): z=r.dl[k&(r.dl.abs()<8)]; print('%-28s n %4d mean %+.2f +- %.2f'%(nm,len(z),z.mean(),z.std()/len(z)**.5),np.histogram(z,B)[0])
sh('near',nr); f=((r.doca>40)|(r.vax>100)); sh('far',f)
for a,b in ((0,45),(45,60),(60,90),(90,130),(130,181)): sh('far, place angle %d-%d'%(a,b),f&(r.phi>=a)&(r.phi<b))
for l in sorted(r.lab.unique()): sh('far '+l,f&(r.lab==l))
r.to_parquet('rest3.parquet')
