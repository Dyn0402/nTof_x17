import pandas as pd,numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R=pd.read_parquet('nb4.parquet'); D=pd.read_parquet('obs.parquet'); f,ax=plt.subplots(1,2,figsize=(9.5,3.9))
for a,(c,B,q,o,x) in zip(ax,(('vax',np.array([0,10,20,30,45,60,80,100,125,150.]),R,D,'Vertex distance from the capsule axis [mm]'),('open',np.array([30,50,60,70,80,90,100,115,140.]),R[R.vax<20],D[D.vax<20],'Opening angle [deg], vertex < 20 mm'))):
    w=np.diff(B)/10; h=lambda z,ww:np.histogram(z[c],B,weights=ww)[0]/w; u=h(o[o.off],-o.wt[o.off]); y=u*0; 
    for lab,k,col in (('Unrelated',None,'#c9c9c9'),('Crossing electrons',['cross'],'#9ecae1'),('Al captures',['al','alm1','ale1'],'#fdd0a2'),('$^{12}$B, two electrons',['b12'],'#a1d99b')):
        v=u if k is None else h(q[q.kind.isin(k)],q.w[q.kind.isin(k)]); a.bar(B[:-1],v,np.diff(B),bottom=y,align='edge',color=col,label=lab,lw=0); y=y+v
    n=np.histogram(o[c][o.inn],B)[0]; m=(B[1:]+B[:-1])/2; a.errorbar(m,n/w,np.sqrt(np.maximum(n,1))/w,fmt='ko',ms=4,lw=1,label='Seen'); a.set_xlabel(x); a.set_ylabel('Pairs per 10 '+('mm' if c=='vax' else 'deg'))
ax[0].axvline(20,color='.4',ls=':'); ax[0].legend(frameon=False,fontsize=8.5); f.tight_layout(); f.savefig('fig_neigh.png',dpi=150)
