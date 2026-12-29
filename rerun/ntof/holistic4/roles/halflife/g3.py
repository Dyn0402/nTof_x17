"""g3.py -- gain law per bar g(E,t) = [p0 + p1 (E-5)/3] exp(-(t-10)/T) %, from the shape of the spectrum in slices from 8 ms on; counts of 12B and captures free per slice. -> gain_law.csv, w/gain_law.npz"""
from shape2 import *; from concurrent.futures import ProcessPoolExecutor as PE
S3=np.array([8,9,10,11,12,13,14,16,18,20,22.5,25,28,32,37,42,50,60,79.])
class Law(Fit2):
    """parameters: b, c, la, lc, K, (p0,p1,lnT), h"""
    def __init__(s,*a,Tp=(np.log(10),.6),comp=True,**k):
        super().__init__(*a,**k); s.tm=(s.sl[1:]+s.sl[:-1])/2; s.fr=[0,1,2]; s.Tp=Tp; s.comp=comp; s.p0=np.r_[s.p0[:s.nB+s.nC+2*(s.ns-1)+1],.05,.05,s.Tp[0],0.]
    def gE(s,g,j,E): return (g[0]+(g[1]*(E-5)/3 if s.comp else 0))*np.exp(-(s.tm[j]-10)/np.exp(g[2]))
    def mu(s,p):
        b,c,la,lc,K,g,h=s.split(p); Bc=cum(np.exp(np.clip(s.BB@b,-30,40))); S=np.exp(np.clip(s.BC@c,-30,40))*s.cut; Cc=cum(S); Ch=cum(S*s.hs) if s.hard else None; a=s.e*np.exp(np.r_[la,0]); k=s.pw*np.exp(np.r_[0,lc]); m=np.zeros((len(s.ed)-1,s.ns))
        for j in range(s.ns):
            ee=E_of(s.a,s.b,s.mv/(1+.01*s.gE(g,j,s.ed))); F=lambda q:np.diff(np.interp(ee,FE,q)); m[:,j]=F(Bc)*a[j]+(F(Cc)+(h[0]*s.x[j]*F(Ch) if s.hard else 0))*k[j]+(s.cos+F(s.cc)-np.diff(np.interp(s.ed,FE,s.cc)))*s.nb*s.dt[j]*(1+K[0]*s.ek)
        return m
    def res(s,p):
        r=super().res(p); g=s.split(p)[5]; return np.r_[r,(g[2]-s.Tp[0])/s.Tp[1],g[0]/5,g[1]/5]
def job(a): i,ed,sl,sel,nb,k=a; q=None if sel is None else A[eval(sel,{'A':A})]; f=Law(hist(ed,sl,i,q),cosm(ed,i),nb,ed,sl,i,**k).run(); f.lc=f.split(f.p)[3]; return dict(g=f.g,V=f.Vg,chi=f.chi,ndf=f.ndf,K=f.K,h=f.split(f.p)[6][0])
if __name__=='__main__':
    N0,N1=RN.n0.sum(),RN.n1.sum(); OUT={}; rows=[]
    with PE(2) as P:
        for lab,sel,nb,ed,sl,k in (('base',None,NB,ED,S3,{}),('harden',None,NB,ED,S3,dict(hard=.3)),('T prior wide',None,NB,ED,S3,dict(Tp=(np.log(15),1.5))),('from 4.1 MeV',None,NB,ED[ED>=4.09],S3,{}),('dedicated',"A['c']==1",N1,ED,S3,{}),('parasitic',"A['c']==0",N0,ED,S3,{}),('from 10 ms',None,NB,ED,S3[2:],{})):
            o=list(P.map(job,[(i,ed,sl,sel,nb,k) for i in range(8)])); OUT[lab]=np.array([np.r_[x['g'],x['V'].ravel()] for x in o]); print('==',lab,f"chi2 {sum(x['chi'] for x in o):.0f}/{sum(x['ndf'] for x in o)}")
            for i,x in enumerate(o):
                g=x['g']; f=lambda E,t:(g[0]+g[1]*(E-5)/3)*np.exp(-(t-10)/np.exp(g[2])); print('  ','ABCD'[i//2]+str(i%2+1),f"p0 {g[0]:+.2f}+-{x['V'][0,0]**.5:.2f} p1 {g[1]:+.2f}+-{x['V'][1,1]**.5:.2f} T {np.exp(g[2]):.1f} (x{np.exp(x['V'][2,2]**.5):.2f}) chi2 {x['chi']:.0f}/{x['ndf']} cos {x['K']:.3f} h {x['h']:+.3f} | at 20 ms, 3.5/5/8 MeV: {f(3.5,20):+.2f} {f(5,20):+.2f} {f(8,20):+.2f} | 30 ms {f(3.5,30):+.2f} {f(5,30):+.2f} {f(8,30):+.2f}"); rows.append(dict(variant=lab,bar='ABCD'[i//2]+str(i%2+1),p0=g[0],p1=g[1],T=np.exp(g[2]),e0=x['V'][0,0]**.5,e1=x['V'][1,1]**.5,elnT=x['V'][2,2]**.5,chi2=x['chi'],ndf=x['ndf']))
            sys.stdout.flush()
    pd.DataFrame(rows).to_csv('gain_law.csv',index=False); np.savez('w/gain_law.npz',**OUT)
