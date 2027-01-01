"""lev.py -- energy-conserving capture cascades from measured level schemes (CapGam/ENSDF, thermal capture). The files hold lines without levels, so the levels are rebuilt:
 every measured primary line gives a level Sn - E1 (recoil corrected); secondary lines are placed between known levels (ground state, levels fed by primaries, levels found by sums) if the energy fits within 1.5 keV.
 cascade = primary (its intensity), then the level decays with the intensities of the lines placed from it; a level without placed line, and the primary intensity not measured, use Geant4 11.4 cascades with the same energy to share
 (statistical, no strong line above 5 MeV). cascades(Z,N,rng) -> list of arrays [MeV], every photon above 10 keV. check(): photons per band against the measured singles"""
import glob,json,sys,numpy as np
H='/media/ucla/work/ntof_pass2/holistic3/xs/cap/'; sys.path.insert(0,H); from spectra import ISO,SY
ISO={k:list(v) for k,v in ISO.items()}; ISO[28]=ISO[28]; NUC=931.494
def rd(z,a):
    f=glob.glob(f'{H}dl/g_{a}{SY[z]}__*.json')
    if not f: return None
    j=json.load(open(f[0])); R=[(float(g['energy']['value'])/1e3,float(g.get('absoluteIntensity',{}).get('value') or 0)/100,bool(g.get('isPrimaryGamma'))) for g in j['gammaRecords'] if g['energy'].get('value') is not None]
    return np.array([r[:2] for r in R]),np.array([r[2] for r in R])
class Iso:
    def __init__(s,z,a,Q):
        L,p=rd(z,a); E,I=L[:,0],L[:,1]; rec=lambda e:e+e*e/2/(NUC*(a+1)); s.a=a
        pr=p&(I>0); s.pE,s.pI=E[pr],I[pr]
        # Sn of the data set: taken from Q of ISO, corrected with the highest primary if that one goes to the ground state within 6 keV
        m=rec(E[pr]).max() if pr.any() else Q; Q=m if abs(m-Q)<.006 else Q; s.Q=Q
        lv=[0.]+sorted(Q-rec(E[pr])); sec=~p&(I>0); se,si=E[sec],I[sec]
        lv=[x for i,x in enumerate(sorted(x for x in lv if x>-.003)) ]; U=[]
        for x in lv:
            if not U or x-U[-1]>.0015: U.append(max(x,0.))
        # strong secondaries without a place: new level at the line energy if it is fed by nothing known (ground-state line)
        for _ in range(2):
            A=np.array(U); D=A[:,None]-A[None,:]
            for e,i in sorted(zip(rec(se),si),key=lambda q:-q[1]):
                if i<.003: break
                if np.abs(D-e).min()>.0015 and np.abs(np.array(U)-e).min()>.0015 and e<Q-.3: U.append(e)
            U=sorted(U)
        s.U=np.array(U); D=s.U[:,None]-s.U[None,:]; s.out={k:[] for k in range(len(U))}; used=0
        feed=np.zeros(len(U)); 
        for e,i in zip(s.pE,s.pI): feed[np.abs(s.U-(Q-rec(e))).argmin()]+=i
        for e,i in sorted(zip(se,si),key=lambda q:-q[0]):
            c=np.argwhere(np.abs(D-rec(e))<.0015)
            if not len(c): continue
            d=np.abs(D[c[:,0],c[:,1]]-rec(e)); w=np.exp(-.5*(d/.0005)**2)*(feed[c[:,0]]+.02*(feed[c[:,0]]>0)+1e-4); w/=w.sum()+1e-30; used+=i*e
            for (u,l),x in zip(c,w):
                if x>.05: s.out[u].append((e,i*x,l))
        s.placed=used/max((se*si).sum(),1e-9); s.sumE=(E*I).sum()/Q
        s.P=min(s.pI.sum(),1.); s.pp=s.pI/s.pI.sum(); s.pl=np.array([np.abs(s.U-(Q-rec(e))).argmin() for e in s.pE])
        s.T={k:(np.array([x[1] for x in v])/sum(x[1] for x in v),[(x[0],x[2]) for x in v]) for k,v in s.out.items() if v}
        s.nx=Q-s.pE
    def one(s,r,stat):
        if r.random()>s.P: return stat(s.Q,r)
        k=r.choice(len(s.pE),p=s.pp); o=[s.pE[k]]; l=s.pl[k]; n=0
        while s.U[l]>.01 and n<12:
            n+=1; t=s.T.get(l)
            if t is None: o+=list(stat(s.U[l],r)); break
            j=r.choice(len(t[0]),p=t[0]); e,l2=t[1][j]; o.append(e); l=l2
        return np.array([x for x in o if x>.01])
G4={}
def g4(z):
    if z not in G4:
        try: G4[z]=[np.array(l.split(',')[4:],float)/1e3 for l in open(f'{H}spectra_g4/o114/z{z}.csv') if l[0]!='A' and len(l.split(','))>4]
        except OSError: G4[z]=g4(26)
    return G4[z]
def stat(z):
    L=g4(z); S=[c for c in L if c.max()<6.5]; S=S or L
    def f(Ex,r):
        if Ex<1.2: return np.array([Ex])
        c=S[r.integers(len(S))]; 
        if Ex>6: return c*Ex/c.sum()
        o=[]; rest=Ex                                     # evaporation like, dipole, constant temperature .9 MeV
        while rest>1.2 and len(o)<5: x=np.linspace(.3,rest,60); w=x**3*np.exp(-(x)/.9); e=r.choice(x,p=w/w.sum()); o.append(e); rest-=e
        return np.array(o+([rest] if rest>.05 else []))
    return f
ISOS={}
def isos(z):
    if z not in ISOS:
        v=[]
        for a,ab,s,q in ISO.get(z,[]):
            if rd(z,a) is not None: v.append((ab*s,Iso(z,a,q)))
        ISOS[z]=v
    return ISOS[z]
def cascades(z,N,r):
    if z==1: return [np.array([2.2232])]*N
    v=isos(z)
    if not v or z==82: L=g4(z); return [L[i] for i in r.integers(0,len(L),N)]
    w=np.array([x[0] for x in v]); k=r.choice(len(v),N,p=w/w.sum()); f=stat(z); return [v[i][1].one(r,f) for i in k]
if __name__=='__main__':
    r=np.random.default_rng(1); B=[0,.5,1,2,3,4,5,6,7,8,12]
    for z in(13,14,17,20,22,24,25,26,28,29,19,11,7):
        v=isos(z); C=cascades(z,20000,r); m=np.mean([(c>.1).sum() for c in C]); q=np.mean([c.sum() for c in C]); h=np.histogram(np.concatenate(C),B)[0]/len(C); W=sum(x[0] for x in v); t=np.zeros(len(B)-1)
        for x,i in v: L,p=rd(z,i.a); t+=x/W*np.histogram(L[:,0],B,weights=L[:,1])[0]
        print(SY[z],'Q %.2f sum %.2f mult %.2f'%(sum(x*i.Q for x,i in v)/W,q,m),'P',[round(i.P,2) for x,i in v],'placed',[round(i.placed,2) for x,i in v],'meas sum/Q',[round(i.sumE,2) for x,i in v]); print('   model',h.round(3)); print('   lines',t.round(3))
