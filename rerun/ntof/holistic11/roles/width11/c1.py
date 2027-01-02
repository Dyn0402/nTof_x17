"""c1.py -- early capture tracks: missing variance V against Geant4 with the same detector model as the 12B. Early histogram = captures (Geant4 (x) Gauss(V), shifted) + 12B (late data, amplitude fixed by tracks above 8.5 MeV) + parabola. -> c1.csv"""
from beamw import *
import sys
def fitc(y,ey,late,s,w,quad=True):
    h=np.histogram(s-med(s),FX,weights=w)[0]; h=h/h.sum(); F=np.fft.rfft(h); xc=(ED[1:]+ED[:-1])/2; k=abs(xc)<80; B=np.c_[np.ones(len(xc)),xc/80,(xc/80)**2]
    def mod(p):
        m=smear(F,len(h),p[0],p[1])
        A=np.c_[m,B]; r=(y-late)/ey; q=np.linalg.lstsq((A/ey[:,None])[k],r[k],rcond=None)[0]; return ((r-(A/ey[:,None])@q)[k]**2).sum(),q,A@q
    r=min((minimize(lambda p:mod(p)[0] if abs(p[1])<30 and -60<p[0]<400 else 1e9,[v,0.],method='Nelder-Mead',options=dict(xatol=.02,fatol=.01)) for v in(3.,40.)),key=lambda r:r.fun); V,sh=r.x; dv=4.; g=lambda V:minimize(lambda q:mod([V,q[0]])[0],[sh],method='Nelder-Mead').fun; c=(g(V+dv)+g(V-dv)-2*r.fun)/dv**2; _,q,_=mod(r.x); return V,(2/max(c,1e-9))**.5*max(1,(r.fun/(k.sum()-6))**.5),sh,r.fun,k.sum()-6,q[0]
if __name__=='__main__':
    R=[]; rng=np.random.default_rng(3)
    for a in 'AC':
        d=data(a,lo=3e6,hi=76e6); d=d[clean(d.x,d.y,a)]; d['s']=(d.x-LC[a]*d.tx)/np.sqrt(1+d.tx**2); d['yt']=d.y-LC[a]*d.ty+35; L=d.t>30; m0=med(d.s[L&d.E.between(3,9)]); d['s']-=m0; cs=pd.read_parquet(f'cap_{a}.parquet'); cs=cs[clean(cs.x,cs.y,a)]; b12=load(a); wb=weight(b12,VAR['page'])
        for (t0,t1) in((5,8),(8,12),(5,12)):
            e=d.t.between(t0,t1); hi=d.E.between(8.5,12)&(d.s.abs()<40); n1,n2=(hi&e).sum(),(hi&L).sum(); f=n1/n2
            for nm,(ylo,yhi) in dict(nose=(-85,-25),all=(-85,60)).items():
                for E0,E1 in((3,7.5),(3,4),(4,5),(5,6),(6,7.5)):
                    k=d.E.between(E0,E1)&d.yt.between(ylo,yhi); y=np.histogram(d.s[k&e],ED)[0].astype(float); l=np.histogram(d.s[k&L],ED)[0]*f; ey=np.sqrt(y+1+l*f); q=cs[cs.E.between(E0,E1)&cs.yt.between(ylo,yhi)]; s=(q.s0+q.e).to_numpy(float); w=q.w.to_numpy(float); w=ew(d.E[k&e],q.E,w,np.arange(E0,E1+.01,.5)); o=fitc(y,ey,l,s,w); u=pd.factorize(q.id)[0]; es=np.std([fitc(y,ey,l,s,w*rng.poisson(1,u.max()+1)[u])[0] for _ in range(6)]) if t1-t0>5 else np.nan; o2=fitc(y,ey,l*(1+n1**-.5),s,w)[0]
                    kb=b12.E.between(E0,E1)&b12.yt.between(ylo,yhi); R.append(dict(arm=a,t=f'{t0}-{t1}',h=nm,E0=E0,E1=E1,V=o[0],eV=o[1],eSim=es,d12B=o2-o[0],sh=o[2]+med(s),chi2=o[3],ndf=o[4],Ncap=o[5],N12B=l.sum(),f=f,ef=f/n1**.5,nsim=q.id.nunique(),width=r68(s,w))); print({i:(round(v,2) if isinstance(v,float) else v) for i,v in R[-1].items()},flush=True)
    pd.DataFrame(R).to_csv('c1.csv',index=False)
