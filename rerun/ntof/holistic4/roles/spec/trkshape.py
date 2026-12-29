import sys; from sl import *; from trk import L,simtr; import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
M=simtr(); M['path']=np.sqrt(1+M.tu**2+M.tv**2); fig,ax=plt.subplots(2,4,figsize=(17,8)); r=np.random.default_rng(1)
for q,b in enumerate(BARS):
    a,i=b[0],int(b[1])-1; o=a+str(2-i); d=L[(L.arm==a)&(L.path<1.05)]; d=d[d[f'p{i+1}']/EDG[b]>d[f'p{2-i}']/EDG[o]][f'p{i+1}'].to_numpy(); m=M[(M.arm==G4[a])&(M.path<1.05)]; u,v=('pL','pR') if i==0 else('pR','pL'); em=S.ED.edge_MeV_e; E=m[(m[u]/em[b]>m[v]/em[o])&(m[u]>.3)][u].to_numpy(float); ed=np.linspace(0,10,101); A=ax.flat[q]
    x=S.plastic_mV(4.,b); y,_=np.histogram(d/x*4,ed); A.step(ed[1:],y/y[35:50].sum(),'k')
    for w,c in((.03,'b'),(.1,'r'),(.17,'orange')): s=np.concatenate([S._pearson(E,r.normal(size=len(E)),2*w,0) for _ in range(8)]); s=s[s/4*x>EDG[b]]; h,_=np.histogram(s,ed); A.step(ed[1:],h/h[35:50].sum(),c,lw=.8)
    A.set_title(f'{b} n={len(d)} edge {EDG[b]/x*4:.2f}'); A.axvline(1.12*EDG[b]/x*4)
plt.savefig('t1.png',dpi=60)
