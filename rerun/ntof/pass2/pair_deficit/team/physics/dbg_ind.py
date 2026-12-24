"""Independent estimate of r2 (one-gamma e+e-) for captures in the capsule aluminium.  XCOM + Klein-Nishina + Bethe-Heitler-like sharing + Highland scattering.  usage: indep.py [lines=iaea|ndl|lone] [msc=1.0] [N=4e6] [seed]"""
import numpy as np, sys, json
o=dict(lines='iaea',msc=1.,N=4e6,seed=1,ang=1.,share='flat',tan=.5,thr=.5,sig=8.92,pthr=0.,tmin=.12)
for a in sys.argv[1:]: k,v=a.split('='); o[k]=type(o[k])(float(v)) if not isinstance(o[k],str) else v
rng=np.random.default_rng(int(o['seed'])); ME=.511; N=int(o['N'])
# ---- geometry of the capsule (STEP profile, y = beam, nose at -35), mm
yA=np.array([-35,-34,-33,-31,-29,-27,-25,-23,-21,-20,20,21,23,25,27,29,31,33,35,37,39,40,51.]); rA=np.array([0,3.803,5.287,7.206,8.48,9.375,9.994,10.386,10.6,10.6,10.6,10.6,10.386,9.994,9.375,8.48,7.206,5.747,4.708,4.015,3.621,3.5,3.5])
yG=np.array([-29.5,-28,-26,-24,-22,-20,20,22,24,26,28,30,32,34,36,38,40,44,50.7]); rG=np.array([0,6,8,9.165,9.798,10,10,9.798,9.165,8,6.299,4.842,3.66,2.711,1.967,1.41,1.026,.75,.75])
rC=rA+np.where(rA>0,.9,0.)
def region(p):
    r=np.hypot(p[:,0],p[:,2]); y=p[:,1]; f=lambda Y,R:np.interp(y,Y,R,left=-1,right=-1)
    return np.where(r<f(yG,rG),0,np.where(r<f(yA,rA),1,np.where(r<f(yA,rC),2,3)))
#          He3   Al    CFRP  air
rho=np.array([.0627,2.699,1.55,.0012]); X0=np.array([71.,24.01,42.,36.6]); ZA=np.array([.667,.4818,.507,.499]); Z2A=np.array([2*3/3.016,13*14/26.98,3.6,7.3*8.3/14.5])   # pair ~ Z(Z+1)/A
# ---- cross sections
XC={z:np.loadtxt(f'xcom_{z}.txt') for z in (6,13,29)}
def kn(E):
    k=E/ME; return .6022*2*np.pi*.07940788*((1+k)/k**2*(2*(1+k)/(1+2*k)-np.log(1+2*k)/k)+np.log(1+2*k)/(2*k)-(1+3*k)/(1+2*k)**2)   # cm2/g for Z/A = 1
def pair(E,z2a): 
    t=lambda z:np.interp(E,XC[z][:,0],XC[z][:,2]+XC[z][:,3]); a,b=t(6),t(13); s6,s13=6*7/12.011,13*14/26.98
    return z2a*(a/s6+(b/s13-a/s6)*np.clip((z2a-s6)/(s13-s6),0,1))
# ---- capture points: beam along +y, 1/v capture in Al, 3He black, CFRP scattering ignored
n=N; xz=rng.normal(0,o['sig'],(4*n,2)); xz=xz[np.hypot(*xz.T)<10.6][:n]
ys=np.arange(-35,51,.1); D=np.zeros((len(xz),len(ys)),np.float32) if False else None
r=np.hypot(*xz.T); rb=np.linspace(0,10.6,107); cdfs=[]; tot=[]
for rr in rb:
    p=np.c_[np.full(len(ys),rr),ys,np.zeros(len(ys))]; g=region(p); T=np.exp(-np.cumsum(g==0)*.1*4.5)*np.exp(-np.cumsum(g==2)*.01*1.55*.25); d=(g==1)*T; tot.append(d.sum()); cdfs.append(np.cumsum(d)/max(d.sum(),1e-9))
ib=np.clip(np.rint(r/.1).astype(int),0,106); w0=np.array(tot)[ib]; u=rng.random(len(r)); y=np.empty(len(r))
for b in np.unique(ib): m=ib==b; y[m]=np.interp(u[m],cdfs[b],ys)
pos=np.c_[xz[:,0],y,xz[:,1]]; keep=rng.random(len(w0))<w0/w0.max(); pos=pos[keep]; n=len(pos)
print('captures',n,'mean y',pos[:,1].mean(),'mean Al path per beam neutron (mm)',w0.mean()*.1)
# ---- gamma lines, per capture
ns_={}; exec(open('ndl.py').read().split("s=sum")[0],ns_); L=np.array([(e,m) for e,m,_ in ns_['G'] if e>2.0])
if o['lines']!='ndl':
    f,g={'iaea':(.0493/.231,.0081/.231),'lone':(.2681,.041)}[o['lines']]; L[np.argmin(abs(L[:,0]-7.726)),1]=f; L[np.argmin(abs(L[:,0]-7.695)),1]=g
mult=L[:,1].sum(); E=rng.choice(L[:,0],n,p=L[:,1]/mult); print('gammas > 2 MeV per capture',mult)
c=rng.uniform(-1,1,n); f=rng.uniform(0,2*np.pi,n); s=np.sqrt(1-c*c); d=np.c_[s*np.cos(f),c,s*np.sin(f)]
# ---- forced interaction: capsule, or air + chamber front, chosen by optical depth
st=.25; ns=int(90/st); tau=np.zeros((n,ns),np.float32); mu=np.array([rho[k]*(ZA[k]*kn(E)+pair(E,Z2A[k])) for k in range(4)]).T/10   # per mm
idx=np.arange(n); q=pos.copy()
for i in range(ns):
    g=region(q+d*st*(rng.random((n,1)))); tau[:,i]=mu[idx,g]*(g<3)*st; q+=d*st
cum=np.cumsum(tau,1); T1=cum[:,-1]
# chamber front, mm depth from the axis: arm frame w.  layers (mat g/cm2, Z/A, Z2/A)
W0=204.2; FR=[('air',.0012*18.,.499,4.17,190.),('mylar',.0084+.00005,.52,3.6,W0),('gasA',.00164*.7,.46,15.,W0+4),('kapton',.0071,.513,3.5,W0+7.2),('cu',.0081,.456,29*30/63.5,W0+7.3),('gas',.00164*.7,.46,15.,W0+10)]
def arm(v,k):       # rotate about y so that arm k is along +x; u = tangential
    ca,sa=[(1,0),(0,1),(-1,0),(0,-1)][k]; return np.c_[v[:,0]*ca+v[:,2]*sa,v[:,1],-v[:,0]*sa+v[:,2]*ca]
k=np.zeros(n,int); best=np.full(n,-9.)
for a in range(4): dx=arm(d,a)[:,0]; m=dx>best; k[m]=a; best[m]=dx[m]
muF=np.array([(za*kn(E)+pair(E,z2)*np.where(nm=='cu',1.,1.))*t for nm,t,za,z2,_ in FR]).T/np.maximum(best,.2)[:,None]
cu=np.interp(E,XC[29][:,0],XC[29][:,2]+XC[29][:,3]); muF[:,4]=(.456*kn(E)+cu)*.0081/np.maximum(best,.2)
T2=muF.sum(1); Tt=T1+T2; wt=1-np.exp(-Tt); a=rng.random(n)*Tt; cap=a<T1
j=(cum<a[:,None]).sum(1).clip(0,ns-1); x=pos+d*(st*(j+rng.random(n)))[:,None]
g=region(x); jf=(np.cumsum(muF,1)<(a-T1)[:,None]).sum(1).clip(0,len(FR)-1); wf=np.array([z[4] for z in FR])[jf]; wf=np.where(jf==0,rng.uniform(15,W0,n),wf)
xf=np.empty_like(x)
for a_ in range(4):
    m=(~cap)&(k==a_); pa=arm(pos[m],a_)[:,0]; xf[m]=pos[m]+d[m]*((wf[m]-pa)/best[m])[:,None]
x=np.where(cap[:,None],x,xf)
za=np.where(cap,ZA[g],np.array([z[2] for z in FR])[jf]); z2=np.where(cap,Z2A[g],np.array([z[3] for z in FR])[jf])
pp=pair(E,z2); pp=np.where((~cap)&(jf==4),cu,pp); isP=rng.random(n)<pp/(pp+za*kn(E))
def rot(d,ct,ph):
    st_=np.sqrt(np.clip(1-ct*ct,0,1)); h=np.where(abs(d[:,2:3])<.9,[[0,0,1.]],[[1.,0,0]]); a=np.cross(h,d); a/=np.linalg.norm(a,axis=1)[:,None]; b=np.cross(d,a)
    r=st_[:,None]*(np.cos(ph)[:,None]*a+np.sin(ph)[:,None]*b)+ct[:,None]*d; return r/np.linalg.norm(r,axis=1)[:,None]
# Compton electron
m=~isP; nc=m.sum(); Ec=E[m]; eps=np.empty(nc); todo=np.arange(nc)
while len(todo):
    e0=Ec[todo]; em=1/(1+2*e0/ME); t=em**rng.random(len(todo)); s2=(ME/e0*(1-t)/t); s2=s2*(2-s2); ok=rng.random(len(todo))<(1/t+t-s2)/(1/t+t); eps[todo[ok]]=t[ok]; todo=todo[~ok]
Te=Ec*(1-eps); ce=(1+Ec/ME**-1/ME**2*0+Ec/ME)*np.sqrt((1-eps)*Ec/ME/((1-eps)*Ec/ME*(Ec/ME)**2+2*(Ec/ME)**2))
ce=(1+Ec/ME)/ (Ec/ME) * np.sqrt(Te/(Te+2*ME))     # exact two-body
# leptons: list 1 (all) and 2 (pairs)
lead=dict(p=np.empty((n,3)),d=np.empty((n,3)),T=np.zeros(n)); T1l=np.zeros(n); d1=np.empty((n,3)); T2l=np.zeros(n); d2=d.copy()
ph=rng.uniform(0,2*np.pi,n); T1l[m]=Te; d1[m]=rot(d[m],np.clip(ce,-1,1),ph[m])
K=E[isP]-2*ME; np_=isP.sum(); xs=rng.random(np_)
if o['share']=='dome': xs=rng.beta(1.6,1.6,np_)
for Tl,dl,xx,dph in ((T1l,d1,xs,0.),(T2l,d2,1-xs,np.pi)):
    Tl[isP]=xx*K; uu=np.sqrt(1/(1-rng.random(np_)*.9999)-1)*o['ang']; th=np.minimum(uu*ME/(Tl[isP]+ME),3.0); dl[isP]=rot(d[isP],np.cos(th),ph[isP]+dph)
P=np.r_[x,x[isP]]; Dd=np.r_[d1,d2[isP]]; T=np.r_[T1l,T2l[isP]]; own=np.r_[np.arange(n),np.where(isP)[0]]; inc=np.r_[cap,cap[isP]]; JF=np.r_[jf,jf[isP]]
m=isP&cap; mm=m&(E>7.6); print('MINE conversions/capture in capsule',(wt[m].sum())*mult/n,'7.7 line',wt[mm].sum()*mult/n); print('capture y q',np.quantile(pos[:,1],[.1,.25,.5,.75,.9]).round(1),'mean r',np.hypot(pos[:,0],pos[:,2]).mean())
o1=np.degrees(np.arccos((d1[mm]*d2[mm]).sum(1).clip(-1,1))); print('opening q',np.quantile(o1,[.1,.25,.5,.75,.9]).round(1))
