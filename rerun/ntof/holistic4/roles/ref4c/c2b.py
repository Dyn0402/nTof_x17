"""c2b.py -- early spectrum 1-19.9 ms in 1 MeV bins to 14 MeV, data (constant part measured from production's late time shape) against the room Geant4 with own smearing; jackknife over jobs for the Geant4 error; pile-up from the measured rates; variants."""
from lib4c import *; np.set_printoptions(linewidth=230,precision=2,suppress=True)
E=np.array([1,1.75,2,3,4,5,6,7,8,9,10,11,14.]); T0,T1=1.0079,19.9; ex=lambda a,b,t=29.14:np.exp(-a/t)-np.exp(-b/t)
# constant and 12B part of production per bar from 32-50, 50-79 ms
def late(b,g=1.,ds=1.):
    a,Q=cnt('prod',b,E,32,50,g,ds); c,_=cnt('prod',b,E,50,79,g,ds); a=a/Q; c=c/Q; M=np.array([[ex(32,50),18.],[ex(50,79),29.]]); s=np.linalg.solve(M,np.array([a,c])); C=np.linalg.inv(M); vs=C[0,0]**2*a/Q+C[0,1]**2*c/Q; vc=C[1,0]**2*a/Q+C[1,1]**2*c/Q; return s[0],np.maximum(s[1],0),vs,vc
def data(per,g=1.,ds=1.,t0=T0,t1=T1,gb=None,sub='two',f=1.):
    D=[];V=[];S=[]
    for i,b in enumerate(BARS):
        gg=g*(gb[i] if gb is not None else 1.); n,Q=cnt(per,b,E,t0,t1,gg,ds)
        if sub=='two': B,c,vb,vc=late(b,1. if gb is None else 1.,ds); s=f*F[per]*B*ex(t0,t1)+c*(t1-t0); vs=(F[per]*ex(t0,t1))**2*vb+(t1-t0)**2*vc
        else: p,QP=cnt('prod',b,E,32,79,1.,ds); s=F[per]*p/QP*ex(t0,t1)/ex(32,79); vs=s*0
        D.append(n/Q-s); V.append(n/Q**2+vs); S.append(s)
    return np.array(D),np.array(V),np.array(S)
W=pd.read_csv(H3+'xs/cap/reweight_capture.csv').pivot(index='Z',columns='Edep_lo',values='weight').ffill(axis=1).clip(.1,8).fillna(1.); LU=np.ones((120,24))
for z in W.index: LU[z]=W.loc[z].to_numpy()
def smear(L,z,a,b,sk=1.4):
    L=np.maximum(L,1e-4); r=np.sqrt(a*a/L+b*b); g=np.clip(sk*r,1e-3,2.); return L*np.maximum(1+r*(2/g)*(np.maximum(g/6*(z-g/6)+1,0)**3-1),0)
_m={}
def MC(s):
    if s not in _m: z=np.load(f'../hard/mc_{s}.npz',allow_pickle=True); _m[s]={k:z[k] for k in('p','arm','ms','w','kind','Z','job')}
    return _m[s]
def sim(s,wx=1.,sk=1.4,lu=True,t0=T0,t1=T1,nrep=6,seed=3,jk=False,db=0.):
    x=MC(s); r=np.random.default_rng(seed); O=np.zeros((8,len(E)-1)); J=np.zeros((x['job'].max()+1,8,len(E)-1)); Vv=np.zeros((8,len(E)-1))
    for i,b in enumerate(BARS):
        t=TB.loc[('prod',b)]; k=int(b[1])-1; q=np.flatnonzero((x['arm']=='DBAC'.index(b[0]))&(x['p'][:,k]>.4)&(x['ms']>t0)&(x['ms']<t1)); e=x['p'][q,k]; w=x['w'][q]*(np.where(x['kind'][q]==1,LU[x['Z'][q],np.minimum((e*2).astype(int),23)],1.) if lu else 1.); P=np.zeros((len(e),len(E)-1))
        for _ in range(nrep): j=np.digitize(smear(e,r.normal(size=len(e)),t.a*wx,np.hypot(t.b*wx,db),sk),E)-1; m=(j>=0)&(j<len(E)-1); P[np.flatnonzero(m),j[m]]+=1/nrep
        O[i]=(w[:,None]*P).sum(0); Vv[i]=((w[:,None]*P)**2).sum(0)
    return O,Vv
if __name__=='__main__':
    G={s:sim(s) for s in('none','B4C','3He','E_none','E_3He','E_nopb')}; print('E lo',E[:-1])
    b=[late(b) for b in BARS]; print('production: constant part 8 bars, Hz',1e3*sum(x[1] for x in b),'+-',1e3*np.sqrt(sum(x[3] for x in b))); print('12B part per pulse (total)',sum(x[0] for x in b))
    for per in('none','B4C','3He'):
        d,v,s=data(per); d1,_,s1=data(per,sub='one'); e=G['E_3He' if per=='3He' else 'E_none']; n=G['E_nopb']; g=G[per]
        print(per); print('  data net  ',d.sum(0)); print('  +-        ',np.sqrt(v.sum(0))); print('  subtracted',s.sum(0),'\n  (theirs)  ',s1.sum(0)); print('  Geant4    ',g[0].sum(0)); print('  +- mc     ',np.sqrt(g[1].sum(0))); print('  edge lead ',e[0].sum(0),'+-',np.sqrt(e[1].sum(0))); print('  edge nolead',n[0].sum(0),'+-',np.sqrt(n[1].sum(0)))
        for nm,q in(('lead',e),('nolead',n)):
            a=g[0]+q[0]; va=g[1]+q[1]; r=d.sum(0)/a.sum(0); print('  ratio',nm,r,'\n     +-',r*np.sqrt(v.sum(0)/d.sum(0)**2+va.sum(0)/a.sum(0)**2))
        f=lambda lo,hi:slice(np.searchsorted(E,lo),np.searchsorted(E,hi)); print('  3-7 lead %.2f  7-9 lead %.2f nolead %.2f, theirs sub 7-9 %.2f'%(d[:,f(3,7)].sum()/(g[0]+e[0])[:,f(3,7)].sum(),d[:,f(7,9)].sum()/(g[0]+e[0])[:,f(7,9)].sum(),d[:,f(7,9)].sum()/(g[0]+n[0])[:,f(7,9)].sum(),d1[:,f(7,9)].sum()/(g[0]+e[0])[:,f(7,9)].sum()))
