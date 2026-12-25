"""q4.py -- IPC and X17 pairs from thermal 3He capture that the data set should contain, against time. Yields: 55 ub (n,g), alpha(M1), E0 estimate (ipc_channels), X17 = 2.5e-2 x 2.1e-3 per capture (the ATOMKI-based number of make_x17_rate.py)."""
import sys; sys.path[:0]=['/home/dylan/PycharmProjects/nTof_x17','/media/ucla/work/ntof_pass2/holistic/yields']
import importlib.util as iu,numpy as np,pandas as pd; from sept26_prelim_analysis import ipc_born as I
sp=iu.spec_from_file_location('ylib','/media/ucla/work/ntof_pass2/holistic/yields/lib.py'); Y=iu.module_from_spec(sp); sp.loader.exec_module(Y); rng=np.random.default_rng(1); W=20.58; ME=.511
ABS=2.39e6; NG=55e-6/5333; IPC_M1=.20136e-6/5333; IPC_E0=.05519e-6/5333; X17=55e-6/5333*5.25e-5; EFF=dict(zip('DBAC',(.51,.15,.79,.66)))     # chamber (gated track) efficiency, trigger 13:00
AZ={'A':0,'D':90,'C':180,'B':270}
def rot(n):                                                 # random orientation
    q=rng.normal(size=(n,4)); q/=np.linalg.norm(q,axis=1)[:,None]; w,x,y,z=q.T; return np.stack([np.stack([1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],-1),np.stack([2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],-1),np.stack([2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)],-1)],1)
def acc(th,e1,e2,w,y0=-50.,ctau=0.,K1=6.,K2=2.):
    n=len(th); R=rot(n); t=np.radians(th); d1=R@np.array([0,0,1.]); d2=np.einsum('nij,nj->ni',R,np.c_[np.sin(t),np.zeros(n),np.cos(t)]); r=10*np.sqrt(rng.random(n)); f=2*np.pi*rng.random(n); P=np.c_[-12.2+r*np.cos(f),np.full(n,y0)+rng.normal(size=n)*3,-5.7+r*np.sin(f)]
    if ctau: s=d1+d2; s/=np.linalg.norm(s,axis=1)[:,None]; P=P+s*(rng.exponential(ctau,n))[:,None]
    H={}
    for a,z in AZ.items():
        c,s=np.cos(np.radians(z)),np.sin(np.radians(z)); N=np.array([s,0,c]); U=np.array([c,0,-s])
        for i,(d,e) in enumerate(((d1,e1),(d2,e2))):
            dn=d@N; dn=np.where(dn>.1,dn,np.nan); q=lambda D:(P@U+(D-P@N)*(d@U)/dn,P[:,1]+(D-P@N)*d[:,1]/dn); u,v=q(239.6); up,vp=q(413.); ins=(abs(u)<190)&(abs(v)<190)&(abs(d@U/dn)<.5)&(abs(d[:,1]/dn)<.5); H[a,i]=(ins&(e-ME>K2),ins&(abs(up)<201)&(abs(vp)<150)&(e-ME>K1))
    out={}; S=w.sum()
    for a in AZ:
        for c in AZ:
            m=(H[a,0][0]&H[c,1][0])&(H[a,0][1]|H[c,1][1]); k=''.join(sorted(a+c)); out[k]=out.get(k,0)+(w*m).sum()/S
    return out,{k:out[k]*EFF[k[0]]*(EFF[k[1]] if k[0]!=k[1] else .45*EFF[k[0]]) for k in out}
def x17(n,m=16.9):
    p=np.sqrt(W*W-m*m); g,b=W/m,p/W; c=rng.uniform(-1,1,n); E=m/2; ps=np.sqrt(E*E-ME**2); s=np.sqrt(1-c*c); z1,z2=g*(ps*c+b*E),g*(-ps*c+b*E); x=ps*s; th=np.degrees(np.arccos((-x*x+z1*z2)/np.hypot(x,z1)/np.hypot(x,z2))); return th,g*(E+b*ps*c),g*(E-b*ps*c),np.ones(n)
N=1000000; res=[]
def one(k,y0=-50.,**kw):
    if k=='X17': t=x17(N)
    else: d=I.sample(k,N,W); t=(d.theta_deg.to_numpy(),d.e_plus.to_numpy(),d.e_minus.to_numpy(),d.weight.to_numpy())
    A,B=acc(*t,y0=y0,**kw); big=acc(t[0],t[1],t[2],t[3]*(t[0]>109),y0=y0,**kw)[1]; F=(t[3]*(t[0]>109)).sum()/t[3].sum(); return A,B,{x:big[x]*F for x in big}
L=pd.read_csv('../trigger/livetime.csv'); NP=(L.drop_duplicates('cls').protons.sum())/7e12; L=L[L.lo>=1.05]
B=np.r_[1.05,1.2,1.5,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,18,20,22,25,28,32,36,40,45,50,55,60,65,70,74]; sh=Y.shape(B,0.); tot=Y.shape(np.r_[1e-3,.001*1e3,1e3],0.).sum(); full=Y.Nn(1e-3,2.); liv=L.assign(w=L.live_fraction*L.protons).groupby('lo').w.sum()/L.groupby('lo').protons.sum(); lf=np.array([liv.get(x,np.nan) for x in B[:-1]]); ab=ABS*sh/full
print('nominal pulses',round(NP),'absorptions/pulse',ABS,'IPC pairs in the data set (1 meV-2 eV)',ABS*NP*(IPC_M1+IPC_E0),'X17',ABS*NP*X17)
Z=pd.DataFrame(dict(lo=B[:-1],hi=B[1:],absorbed_frac=ab/ABS,live=lf))
for k,s in (('M1',IPC_M1),('E0',IPC_E0),('X17',X17)):
    for lab,kw in ((k,{}),(k+' y0=-35',dict(y0=-35.)))+(((k+' tau 4.9 ps',dict(ctau=1.02)),) if k=='X17' else ()):
        A,E,G=one(k,**kw); opp=E['AC']; same=E['AA']+E['CC']; adj=E['AD']+E['CD']; res.append(dict(source=lab,made=ABS*NP*s,geom_all=sum(A.values()),reco_same_AC=same,reco_AC=opp,reco_ADCD=adj,reco_AC_gt109=G['AC'],reco_ADCD_gt109=G['AD']+G['CD']))
        if lab==k: Z[k+'_live']=ab*NP*s*lf; Z[k+'_AC']=Z[k+'_live']*opp; Z[k+'_ADCD']=Z[k+'_live']*adj; Z[k+'_same']=Z[k+'_live']*same
R=pd.DataFrame(res); print(R.to_string()); R.to_csv('q4_acceptance.csv',index=False); Z.to_csv('q4_time.csv',index=False)
for lo,hi in ((1.05,5),(5,8),(8,12),(12,25),(25,74)):
    z=Z[(Z.lo>=lo)&(Z.hi<=hi)]; print(lo,hi,'absorbed %.2f'%z.absorbed_frac.sum(),z.filter(regex='_').drop(columns='absorbed_frac').sum().map('{:.2g}'.format).to_dict())
