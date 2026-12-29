"""cand.py -- residual spectrum 1.01-11 ms, sum of 8 bars, each target: data = G4 (H x h, rest x 1 or x f) + a x edge source + k x element. Element spectra CapGam / ENDF through xs's response, softened like Al in the room simulation. chi2 summed over scale and edge amplitude."""
import re,sys; from lib import *; from scipy.optimize import nnls
import importlib.util
src=open(H3+'xs/cap/fold.py').read().split('def right(z)')[0]; sys.path.insert(0,H3+'xs/cap'); src=re.sub(r'^""".*?"""','',src,flags=re.S); Psave=P; exec(src); P=Psave
import spectra as SP
np.set_printoptions(linewidth=200,precision=2,suppress=True)
E=np.array([1,1.25,1.5,1.75,2,2.25,2.5,2.75,3,3.5,4,4.5,5,5.5,6,6.5,7,7.5,8,9.]); T=np.array([1.0079,11.]); HA=slice(8,16); SO=slice(0,3)
def deposit(h): d=cnt(h); c=np.r_[0,np.cumsum(d)]; return np.diff(np.interp(E,np.arange(131)*.1,c))   # counts per capture in E bins
HV={}
AB=dict(Ti={46:(8.25,.59,8.88),47:(7.44,1.63,11.63),48:(73.7,7.84,8.14),49:(5.41,1.86,10.94)},Zn={64:(49.2,.76,7.98),66:(27.7,.85,7.05),67:(4.,6.8,10.2),68:(18.5,1.07,6.48)},Ag={107:(51.8,37.6,7.27),109:(48.2,91,6.81)},Cd={111:(100,1,9.39)},Sm={149:(100,1,7.99)},Gd={155:(14.8,60700,8.54),157:(15.65,254000,7.94)},Hf={177:(18.6,375,7.63),178:(27.3,85,6.10)},W={182:(26.5,19.9,6.19),183:(14.3,10.4,7.41),186:(28.4,38.1,5.47)},I={127:(100,1,6.83)},Cs={133:(100,1,6.89)},Ta={181:(100,1,6.06)},Au={197:(100,1,6.51)},Hg={199:(100,1,8.03)},Co={59:(100,1,7.49)},V={51:(100,1,7.31)},P={31:(100,1,7.94)},S={32:(100,1,8.64)},Be={9:(100,1,6.81)})
ZN=dict(Ti=22,Zn=30,Ag=47,Cd=48,Sm=62,Gd=64,Hf=72,W=74,I=53,Cs=55,Ta=73,Au=79,Hg=80,Co=27,V=23,P=15,S=16,Be=4)
_H=SP.H
for n,iso in AB.items():
    t=0;w=0
    for a,(ab,s,q) in iso.items():
        src_=open(f'endf/{ZN[n]}_{a}.txt').read()
        import tempfile; os.makedirs('tmpx/dl/endf',exist_ok=True); open(f'tmpx/dl/endf/{ZN[n]}_{a}.txt','w').write(src_); SP.H='tmpx/'
        try: r=SP.endf_iso(ZN[n],a)
        except Exception as x: print(n,a,'fail',x); r=None
        SP.H=_H
        if r is None or r.sum()==0: continue
        t=t+ab*s*r*(q/(r*mid).sum() if (r*mid).sum()>0 else 0); w+=ab*s
    if w: HV[n]=t/w
for z in (5,6,7,9,11,12,13,14,17,19,20,24,25,26,28,29): 
    c=SP.natural(z,SP.CG); HV[SY[z]]=c[0]
TZ={n:deposit(h) for n,h in HV.items()}
def mono(e): h=np.zeros(len(mid)); h[int(e*100)]=1; return deposit(h)
ES=dict(none='E_none',B4C='E_none',**{'3He':'E_3He'}); per3=['none','B4C','3He']; M={}
for p in per3:
    x=loadmc(p); b=bars(x); q=b[:,3].astype(int); tm=(b[:,1]>T[0])&(b[:,1]<T[1]); k1=x['kind'][q]==1; Zq=x['Z'][q]; h=k1&(Zq==1)
    H=lambda m:(np.histogram(b[m&tm,0],E,weights=b[m&tm,2])[0],np.histogram(b[m&tm,0],E,weights=b[m&tm,2]**2*4)[0])
    e=bars(loadmc(ES[p])); m=(e[:,1]>T[0])&(e[:,1]<T[1]); G=np.histogram(e[m,0],E,weights=e[m,2])[0],np.histogram(e[m,0],E,weights=e[m,2]**2*4)[0]; M[p]=(H(h),H(~h),G,H(k1&(Zq==13)))
al=sum(M[p][3][0] for p in per3); soft=al/al.sum()/(TZ['Al']/TZ['Al'].sum()); soft/=soft[HA].mean(); lE=np.sqrt(E[1:]*E[:-1]); pf=np.polyfit(np.log(lE[:-2]),np.log(soft[:-2]),2); sfit=np.exp(np.polyval(pf,np.log(lE))); sfit[-2:]=sfit[-3]
if __name__=='__main__':
    print('softening',soft,'\nfit',sfit)
SC=(.94,.97,1.,1.03,1.06); DD={(p,s):[u.sum((0,1)) for u in cube(p,T,E,sc=s)] for p in per3 for s in SC}
def fit(p,cols,scale=SC,edge=(0,.5,1.),mixfree=False,serr=.03):
    o=(1e9,)
    for s in scale:
        d,v=DD[p,s]
        for e in edge:
            (h,vh),(n,vn),(g,vg),_=M[p]; vv=v+vh+vn+e*e*vg+(serr*d)**2; A=[h]+([n] if mixfree else [])+list(cols); y=d-e*g-(0 if mixfree else n); r,c=nnls((np.array(A)/np.sqrt(vv)).T,y/np.sqrt(vv)); c2=c*c+((s-1)/.04)**2
            if c2<o[0]: o=(c2,s,e,r)
    return o
if __name__=='__main__':
    print('dof ~',len(E)-1-3); R=[]
    for soften in(1,0):
        s_=sfit if soften else 1.; tot={}
        for n in [None,'mix']+list(TZ):
            r={p:fit(p,[] if n is None else [M[p][1][0]] if n=='mix' else [TZ[n]*s_]) for p in per3}; tot[n]=sum(r[p][0] for p in per3); R.append((soften,n,tot[n],r))
        for so,n,t,r in sorted([x for x in R if x[0]==soften],key=lambda u:u[2]):
            print('soft' if so else 'raw ',str(n).ljust(5),'chi2 %.0f'%t,' | '.join('%s %.0f sc %.2f edge %.1f H %.2f hard+ %.0f'%(p,r[p][0],r[p][1],r[p][2],r[p][3][0],0 if n is None else r[p][3][1]*(M[p][1][0] if n=='mix' else TZ[n]*s_)[HA].sum()) for p in per3))
    g=[1.3,1.8,2.7,3.4,4.2,5.2,6.3,7.5,9.]; print('mono photons',g)
    for p in per3:
        r=fit(p,[mono(e)*1. for e in g]); print(p,'chi2 %.0f sc %.2f edge %.1f H %.2f'%r[:3]+() if 0 else (p,[round(float(u),2) for u in r[:3]],'H',round(r[3][0],2),'photons (hard counts each)',[round(float(k*mono(e)[HA].sum()),1) for k,e in zip(r[3][1:],g)],'rel. number',np.round(r[3][1:]/max(r[3][1:].sum(),1e-9),2)))
