from fit import *
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
S=S[S.u<1786.35e6]; best={'A':(.5,10),'C':(.4,6),'D':(.7,5)}; lin={}
for t in (.5,1,1.5,2,3,4,6,8,12,16,24): 
    r=np.exp(-1/60/t); x=0.; o=np.empty(len(I0))
    for i,v in enumerate(I0): x=x*r+v*(1-r); o[i]=x
    lin[t]=o
fig,ax=plt.subplots(3,1,figsize=(9,8),sharex=True); out=[]
for i,a in enumerate('ACD'):
    q=S[S.arm==a]; w=1/q.e.values; M=design(q,['P','Tm2','To','He']); L=min((lsq(np.c_[M,np.interp(q.u,gI,lin[t])],q.r.values,w)[1],t) for t in lin); s=scan(q,M); 
    lp=[(lsq(np.c_[M,np.interp(q.u,gI,Q[KS.index(k),TS.index(t)])],q.r.values,w)[1],k,t) for k in KS for t in TS]; ok=[(k,t) for x,k,t in lp if x<s[0]+9*s[0]/len(q)]
    print(a,f'gas-like linear filter (same time on and off): {L[0]:.0f} tau {L[1]} h | saturating {s[0]:.0f} k {s[1]} T {s[2]} | 3 sigma set k {min(k for k,_ in ok)}-{max(k for k,_ in ok)} T {min(t for _,t in ok)}-{max(t for _,t in ok)}')
    z=np.interp(q.u,gI,Q[KS.index(s[1]),TS.index(s[2])]); X=np.c_[M,z]; c,_=lsq(X,q.r.values,w); y=q.r.values-X[:,:-1]@c[:-1]; h=(q.u//3600); g=pd.DataFrame(dict(h=h,c=q.cos,y=y,m=z*c[-1],u=q.u)).groupby(['c','h']).mean().reset_index(); g['arm']=a; out.append(g)
    g['d']=pd.to_datetime(g.u,unit='s'); ax[i].plot(g.d[g.c],100*np.expm1(g.y[g.c]),'o',ms=3,label='muons, beam off'); ax[i].plot(g.d[~g.c],100*np.expm1(g.y[~g.c]),'.',ms=3,label='late electrons, beam on'); mm=gI>S.u.min(); ax[i].plot(pd.to_datetime(gI[mm],unit='s'),100*np.expm1(c[-1]*Q[KS.index(s[1]),TS.index(s[2])][mm]),'k-',lw=.7,label='proton model'); ax[i].set_ylabel(f'{a}: charge change [%]'); ax[i].set_ylim(-25,8)
ax[0].legend(ncol=3,fontsize=8); fig.tight_layout(); fig.savefig('fig_refgain.png',dpi=130); pd.concat(out).to_csv('fig_refgain.csv',index=False)
