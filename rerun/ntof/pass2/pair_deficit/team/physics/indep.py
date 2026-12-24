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
if o['lines']=='g4':    # what G4NeutronHPCaptureFS really emits: Poisson lines, 0 or 1 gamma -> one gamma of Q
    lam=sum(m for _,m,_ in ns_['G']); L[:,1]*=1-np.exp(-lam); L[np.argmin(abs(L[:,0]-7.726)),1]+=np.exp(-lam)*(1+lam)
elif o['lines']!='ndl':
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
# ---- electron transport
def loss(T,k):   # collision + radiative, MeV cm2/g;  ESTAR-like
    s=np.array([1.55,1.47,1.63,1.68])[k]*(1+.03*np.log(np.maximum(T,.2)))*np.where(T<1,(1+.25*(1-np.minimum(T,1))**2+.6*np.maximum(.4-T,0)),1); return s*(1+np.array([2,13,6.2,7.3])[k]*(T+.511)/750)
def msc(D,T,x_X0,F,): 
    pb=T*(T+2*ME)/(T+ME); th0=o['msc']*13.6/pb*np.sqrt(x_X0)*F; th=np.minimum(th0*np.sqrt(-2*np.log(rng.random(len(T)))),3.); return rot(D,np.cos(th),rng.uniform(0,2*np.pi,len(T)))
act=np.where(inc&(T>o["tmin"]))[0]; S=.15
for i in range(900):
    if not len(act): break
    g=region(P[act]+Dd[act]*S/2); out=(g==3)&((np.hypot(P[act][:,0],P[act][:,2])>12)|(P[act][:,1]<-36)|(P[act][:,1]>51)|(i>5))
    act=act[~out]; g=g[~out]; 
    if not len(act): break
    gx=rho[g]*S/10; T[act]-=loss(T[act],g)*gx; Dd[act]=msc(Dd[act],np.maximum(T[act],.05),gx/X0[g],.87); P[act]+=Dd[act]*S; act=act[T[act]>o["tmin"]]
good=T>o["tmin"]
# ---- to the arms
res=np.zeros(len(T),int)-1; tr=np.zeros(len(T),bool); dep=np.zeros(len(T)); bar=np.zeros(len(T),int); wall=np.zeros(len(T),bool); TU=np.zeros((len(T),2)); UV=np.zeros((len(T),2))
for a_ in range(4):
    p=arm(P,a_); q=arm(Dd,a_); i=np.where(good&(q[:,0]>.3)&(q[:,0]>=abs(q[:,2])*.6))[0]; p=p[i].copy(); q=q[i].copy(); t=T[i].copy(); jl=np.where(inc[i],-1,JF[i])
    def go(w): nonlocal_=None; s_=(w-p[:,0])/np.maximum(q[:,0],.05); mv=s_>0; p[mv]+=q[mv]*s_[mv][:,None]; return np.where(mv,s_,0)
    def slab(gcm,X,kk,F=.78,mask=None):
        global_=None; c_=np.maximum(q[:,0],.15); xx=gcm/c_*(1 if mask is None else mask); t[:]=np.maximum(t-loss(np.maximum(t,.1),np.full(len(t),kk))*xx,0.); qq=msc(q,np.maximum(t,.05),xx/X,F); q[:]=qq
    for w in np.linspace(20,W0,8): s_=go(w); slab(.0012*s_/10*np.maximum(q[:,0],.15),36.6,3,.72)
    slab(.0085,39.9,2,mask=(jl<1)+(jl==1)*.5); go(W0+7.3); slab(.0012,20,3,.7,mask=jl<3); slab(.0071,40.6,2,mask=(jl<3)+(jl==3)*.5); slab(.0081,12.86,1,mask=(jl<4)+(jl==4)*.5)
    go(W0+7.4); tu,tv=q[:,2]/q[:,0],q[:,1]/q[:,0]; U=p[:,2]+15.9; V=p[:,1]; inside=lambda e:(abs(U+tu*e)<199.7)&(abs(V+tv*e)<180)
    ok=(q[:,0]>.05)&(t>.1)&inside(0)&inside(20)&(abs(tu)<o['tan'])&(abs(tv)<o['tan']); u0=U+tu*27.7; v0=V+tv*27.7
    slab(.0046,20.,3); go(W0+35.2); slab(.007,13.9,1); slab(.09,12.86,1); slab(.061+.026+.02,33.,2)
    go(W0+127.5); uw=p[:,2]; inw=(uw>-225)&(uw<175)&(abs(p[:,1])<250); Eb=t.copy(); slab(.31*inw,43.9,2,.82); dw=(Eb-t)/1.; wl=inw&(dw>o['thr']*.4751)
    go(W0+208); slab(.034,38,2); up=p[:,2]+15.9; inb=(abs(up)>1.5)&(abs(up)<201.5)&(abs(p[:,1])<150); R=np.minimum(t,1.032*2/np.maximum(q[:,0],.2)*1.03*1.75)*inb
    res[i]=np.where(ok,a_,-1); dep[i]=R; bar[i]=(up>0)+2*a_; wall[i]=wl; TU[i]=np.c_[tu,tv]; UV[i]=np.c_[u0,v0]
# trigger per gamma: any wall hit and plastic sum >= thr in one bar (same arm)
thr=(o['pthr'] or o['thr'])*3.3494; key=own*8+bar; uq,iv=np.unique(key,return_inverse=True); sm=np.bincount(iv,dep); fired=np.zeros(n,bool); wa=np.zeros(n*4,bool); np.logical_or.at(wa,own*4+bar//2,wall); ff=(sm>=thr)&wa[uq//8*4+(uq%8)//2]; fired[uq[ff]//8]=True
tk=res>=0; w=wt; W=w*mult/n   # per capture
one=np.zeros(n*4,int); np.add.at(one,own[tk]*4+res[tk],1); one=one.reshape(n,4)
s1=(one>=1).any(1); s2=(one>=2).any(1); f=fired
def rat(a,b): A,B=w[a].sum(),w[b].sum(); return A/B,np.sqrt((w[a]**2).sum())/B
out={'r2_trig':rat(s2&f,s1&f),'r2_notrig':rat(s2,s1),'tracks_per_capture_trig':W[s1&f].sum(),'tracks_per_capture':W[s1].sum(),'pairshare_of_singles':rat(s1&f&isP,s1&f)[0],'share_7.7_pairs':rat(s2&f&(E>7.6),s2&f)[0],'share_7.7_singles':rat(s1&f&(E>7.6),s1&f)[0],'capsule_share_pairs':rat(s2&f&cap,s2&f)[0]}
# separation of triggered pairs at the strips
a1=np.full(n,-1);order=np.where(tk)[0];
i2=np.arange(n,len(T)); mm=tk[i2]&tk[own[i2]]&(res[i2]==res[own[i2]])&f[own[i2]]; sep=np.abs(UV[i2[mm]]-UV[own[i2[mm]]]).max(1); h=np.histogram(sep,[0,24,40,80,400],weights=w[own[i2[mm]]])[0]; out['sep_share_0_24_40_80']=(h/h.sum()).round(3).tolist()
print({k:v for k,v in o.items()}); [print(f'  {k:26s}',np.round(v,6)) for k,v in out.items()]
