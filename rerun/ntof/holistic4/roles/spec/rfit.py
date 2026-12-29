"""rfit.py <half 0|1|2> <shape H|K> [nocos|notrk] -- one response per bar from late single tracks (4 bins of path) and beam-off cosmics (quantiles against A1+A2). mV = f(L), L = smeared light (a,b).
H: f = kL/(1+cL). K: linear to L0, then k(L0+(L-L0)/(1+c(L-L0))). -> resp_<half>_<shape>[_opt].csv"""
import sys; import warnings; warnings.filterwarnings("ignore"); from sl import *; from trk import simtr,PB; from scipy.optimize import minimize
HALF=int(sys.argv[1]) if __name__=='__main__' else 0; SHP=sys.argv[2] if __name__=='__main__' else 'H'; OPT=sys.argv[3] if __name__=='__main__' and len(sys.argv)>3 else ''; S.P=NEW
def f(L,p,shp): k,c,l0=p; L=np.asarray(L,float); return k*L/(1+c*L) if shp=='H' else np.where(L<max(l0,1e-6),k*L,k*(l0+(L-l0)/(1+c*np.maximum(L-l0,0))))
def finv(m,p,shp): g=np.linspace(0,60,12001); return np.interp(m,f(g,p,shp),g)
def cosA(PA,shp): return np.concatenate([finv(dsel(b)[1]*GB[b],PA[b],shp) for b in('A1','A2')])
QS=np.array([15,30,45,60,72,82,90,95]); GB=dict(A1=1.035,A2=.99,B1=1.005,B2=1.0225,C1=1.1033,C2=1.01,D1=.9875,D2=1.0225) if OPT!="nog" else {b:1. for b in BARS}   # gain in beam windows / beam off (lifetime/gainoff.csv, +-.003-.012)
def prep(b,L,M):
    a,i=b[0],int(b[1])-1; o=a+str(2-i); d=L[L.arm==a]; d=d[(d[f'p{i+1}']/EDG[b]>d[f'p{2-i}']/EDG[o])]; m=M[M.arm==G4[a]]; u,v=('pL','pR') if i==0 else('pR','pL'); em=S.ED.edge_MeV_e; m=m[(m[u]/em[b]>m[v]/em[o])&(m[u]>.3)]; r=np.random.default_rng(1); k4=S.plastic_mV(4.,b); ed=np.exp(np.linspace(np.log(1.12*EDG[b]),np.log(2.4*k4),32)); O=[]
    for j in range(4):
        dd=d[d.path.between(PB[j],PB[j+1])][f'p{i+1}'].to_numpy(); E=m[m.path.between(PB[j],PB[j+1])][u].to_numpy(float)*S.LE
        if len(dd)>300: O.append((np.histogram(dd,ed)[0].astype(float),E,r.normal(size=(6,len(E))),ed))
    return O
def chi_t(p,ab,D,shp):
    x2=0.
    for y,E,z,ed in D:
        m=np.histogram(f(np.concatenate([S._pearson(E,zz,*ab) for zz in z]),p,shp),ed)[0]/6.; N=y.sum()/max(m.sum(),1); x2+=((y-N*m)**2/(np.maximum(y,3)+N*N*m+(.03*y)**2)).sum()
    return x2
def chi_c(p,cb,ref,shp,lo=3.6):
    x=finv(cb,p,shp); x=x[x>lo]; r=ref[ref>lo]; q,w=np.percentile(x,QS),np.percentile(r,QS); return ((q/w-1)**2/.014**2).sum()       # ~1 % statistics per quantile, 1 % allowed for the arm
def par(q,shp): return (q[0],q[1],q[4] if shp=='K' else 0.),(abs(q[2]),abs(q[3]))
def fitbar(b,D,cb,ref,shp,opt):
    k0=S.plastic_mV(4.,b)/4.; 
    def g(q):
        p,ab=par(q,shp)
        if not(.4*k0<p[0]<2*k0 and -.03<p[1]<.6 and ab[0]<.5 and ab[1]<.3 and (shp=='H' or 1.<p[2]<7.)): return 1e9
        t=(chi_t(p,ab,D,shp) if opt!='notrk' else 0)+(chi_c(p,cb,ref,shp) if ref is not None and opt!='nocos' else 0)+((ab[0]-.18)/.05)**2          # a: prior from the sources (.15-.25)
        return t
    B=None
    for c0,l0 in((.01,4.),(.06,3.)) if shp=='H' else((.05,4.),(.15,3.),(.15,5.)):
        s=np.array([k0*(1+4*c0 if shp=='H' else 1.),c0,.16,.05]+([l0] if shp=='K' else [])); st=[.06*k0,.03,.04,.04,.8][:len(s)]; r=minimize(g,s,method='Nelder-Mead',options=dict(maxiter=500,fatol=.1,xatol=1e-3,initial_simplex=np.vstack([s]+[s+np.eye(len(s))[i]*st[i] for i in range(len(s))]))); r=minimize(g,r.x,method='Nelder-Mead',options=dict(maxiter=300,fatol=.1,xatol=1e-3)); B=r if B is None or r.fun<B.fun else B
    p,ab=par(B.x,shp); return p,ab,chi_t(p,ab,D,shp),(chi_c(p,cb,ref,shp) if ref is not None else 0.)
if __name__=='__main__':
    L=pd.read_parquet('/media/dylan/data/x17/holistic2/escale/lt.parquet'); L=L[L.ms>34]; L=L if HALF==2 else L[L.run%2==HALF]; L['path']=np.sqrt(1+L.tanx**2+L.tany**2); M=simtr(); M['path']=np.sqrt(1+M.tu**2+M.tv**2); PA={}; R=[]; ref=None
    for b in BARS:
        if b=='B1': ref=cosA(PA,SHP)
        D=prep(b,L,M); p,ab,x1,x2=fitbar(b,D,dsel(b)[1]*GB[b],ref,SHP,OPT); PA[b]=p; R.append(dict(bar=b,k=p[0],c=p[1],L0=p[2],a=ab[0],b=ab[1],x_trk=x1,n_trk=31*len(D),x_cos=x2,res4=np.hypot(ab[0]/2,ab[1]),**{f'g{E:g}':f(E*S.LE,p,SHP)/E/(S.plastic_mV(E,b)/E) for E in(1,2.2,3,4,5,6,7,8,10)},edge=finv(EDG[b],p,SHP)/S.LE,edge0=S.plastic_MeV(EDG[b],b)[0]))
    R=pd.DataFrame(R); n=f'resp_{HALF}_{SHP}'+(f'_{OPT}' if OPT else ''); R.to_csv(n+'.csv',index=False); print(n); print(R.round(3).to_string(index=False))
