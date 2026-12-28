"""spectra.py -- photon spectrum per thermal capture: Geant4 (capg output), ENSDF/CapGam lines (NNDC API), ENDF/B-VIII.0 (MF6 or MF12+15 of MT102). Natural isotopic mix weighted with sigma(thermal) x abundance.  spec[source][Z] = photons per capture in 10 keV bins, 0-12 MeV"""
import glob,json,os,sys,numpy as np
H='/media/ucla/work/ntof_pass2/holistic3/xs/cap/'; ed=np.arange(0,12.001,.01); mid=(ed[1:]+ed[:-1])/2; SY={1:'H',5:'B',6:'C',7:'N',8:'O',9:'F',11:'Na',12:'Mg',13:'Al',14:'Si',16:'S',17:'Cl',18:'Ar',19:'K',20:'Ca',22:'Ti',24:'Cr',25:'Mn',26:'Fe',28:'Ni',29:'Cu',82:'Pb'}
# abundance %, sigma_gamma(0.0253 eV) b [Mughabghab values as carried by CapGam where given], Q = S_n of the product in MeV (AME)
ISO={1:[(1,99.99,.3326,2.2246)],5:[(10,19.9,.305,11.454),(11,80.1,.0055,3.370)],6:[(12,98.93,.00353,4.946),(13,1.07,.00137,8.176)],7:[(14,99.63,.0800,10.833)],8:[(16,99.76,.00019,4.143)],9:[(19,100,.0095,6.601)],11:[(23,100,.530,6.959)],12:[(24,78.99,.0536,7.331),(25,10.0,.200,11.093),(26,11.01,.0384,6.443)],13:[(27,100,.231,7.725)],
 14:[(28,92.22,.177,8.473),(29,4.69,.119,10.609),(30,3.09,.107,6.587)],16:[(32,95.0,.53,8.642)],17:[(35,75.76,43.6,8.580),(37,24.24,.43,6.108)],18:[(36,.334,5.2,8.788),(40,99.6,.66,6.099)],19:[(39,93.26,2.1,7.800),(41,6.73,1.46,7.534)],20:[(40,96.94,.41,8.363),(44,2.09,.88,7.415)],22:[(48,73.7,7.84,8.142)],
 24:[(50,4.345,15.9,9.261),(52,83.79,.76,7.939),(53,9.50,18.2,9.719),(54,2.365,.36,6.246)],25:[(55,100,13.3,7.270)],26:[(54,5.845,2.25,9.298),(56,91.75,2.59,7.646),(57,2.12,2.48,10.045),(58,.28,1.28,6.581)],28:[(58,68.08,4.5,8.999),(60,26.22,2.9,7.820),(61,1.14,2.5,10.596),(62,3.63,14.5,6.838)],29:[(63,69.15,4.50,7.916),(65,30.85,2.17,7.066)],82:[(206,24.1,.0266,6.738),(207,22.1,.622,7.368),(208,52.4,.00023,3.937)]}
hist=lambda e,w:np.histogram(np.clip(e,0,11.999),ed,weights=w)[0]
def g4(d,z,tag=None):
    f=f'{d}/z{tag or z}.csv'; n=0; E=[]; s=0; m=0; q=0; A={}
    for l in open(f):
        if l[0]=='A': continue
        x=l.split(','); n+=1; m+=int(x[1]); s+=float(x[2]); q+=float(x[2])**2; A[int(x[0])]=A.get(int(x[0]),0)+1; E.append(np.array(x[4:],float))
    e=np.concatenate(E)/1e3; return hist(e,np.full(len(e),1/n)),dict(n=n,mult=m/n,sum=s/n/1e3,rms=(q/n-(s/n)**2)**.5/1e3,A=A)
def capgam_iso(sym,a):
    f=glob.glob(f'{H}dl/g_{a}{sym}__*.json')
    if not f: return None
    j=json.load(open(f[0])); e=[];w=[];miss=0; nr=j.get('normalizationFactor',{}).get('value')
    for g in j['gammaRecords']:
        ai=g.get('absoluteIntensity',{}).get('value'); en=g['energy'].get('value')
        if ai is None or en is None: miss+=1; continue
        e.append(en/1e3); w.append(float(ai)/100)
    return hist(np.array(e),np.array(w)),miss,len(j['gammaRecords'])
F=lambda s:float(s) if s.strip()=='' or 'E' in s.upper() else float(s.strip()[0]+s.strip()[1:].replace('+','E+').replace('-','E-')) if s.strip() else 0.
def fl(s):
    s=s.strip()
    if not s: return 0.
    try: return float(s)
    except ValueError:
        h=s[0]; r=s[1:].replace(' ',''); r=r.replace('+','e+').replace('-','e-') if 'e' not in r.lower() else r; return float(h+r)
class Tape:
    def __init__(s,L): s.L=L; s.i=0
    def rec(s): l=s.L[s.i]; s.i+=1; return [fl(l[11*k:11*k+11]) for k in range(6)]
    def vals(s,n):
        o=[]
        while len(o)<n: o+=s.rec()
        return o[:n]
    def tab1(s): h=s.rec(); nr,npt=int(h[4]),int(h[5]); s.vals(2*nr); v=np.array(s.vals(2*npt)); return h,v[::2],v[1::2]
    def tab2(s): h=s.rec(); s.vals(2*int(h[4])); return h
    def lst(s): h=s.rec(); return h,np.array(s.vals(int(h[4])))
def cont(x,y,sc):
    """density y(x) (lin-lin) times sc into bins"""
    if len(x)<2: return np.zeros(len(mid))
    c=np.interp(ed,x,np.r_[0,np.cumsum(np.diff(x)*(y[1:]+y[:-1])/2)]); t=np.interp(ed,x,y,left=0,right=0); return np.diff(c)*sc
def endf_iso(z,a,E0=.0253):
    p=f'{H}dl/endf/{z}_{a}.txt'
    if not os.path.exists(p): return None
    S={}
    for l in open(p): S.setdefault(l[70:72].strip(),[]).append(l.rstrip('\n'))
    h=np.zeros(len(mid))
    if '6' in S:
        t=Tape(S['6']); c=t.rec(); nk=int(c[4])
        for k in range(nk):
            q,ex,ey=t.tab1(); law=int(q[3]); zap=q[0]
            if law==1:
                t2=t.tab2(); ne=int(t2[5]); lep=int(t2[3]); first=True; R=[]
                for _ in range(ne): L,v=t.lst(); R.append((L,v))
                if zap!=0: continue
                j=max([i for i,(L,v) in enumerate(R) if L[1]<=max(E0,R[0][0][1])] or [0]); L,v=R[j]; nd,na,nep=int(L[2]),int(L[3]),int(L[5]); v=v.reshape(nep,na+2); y=np.interp(E0,ex,ey)
                h+=hist(np.abs(v[:nd,0])/1e6,v[:nd,1]*y)
                if nep-nd>1:
                    x,d=v[nd:,0]/1e6,v[nd:,1]*1e6
                    if lep==1: c_=np.r_[0,np.cumsum(np.diff(x)*d[:-1])]; h+=np.diff(np.interp(ed,x,c_))*y
                    else: h+=cont(x,d,y)
            elif law in(0,3,4): pass
            elif law==2:
                t2=t.tab2(); [t.lst() for _ in range(int(t2[5]))]
                if zap==0: h+=hist(np.array([S_Q]),np.array([np.interp(E0,ex,ey)]))
            else: raise ValueError(f'law {law}')
        return h
    if '12' in S:
        t=Tape(S['12']); c=t.rec(); lo=int(c[2]); nk=int(c[4])
        if lo!=1: return None
        if nk>1: t.tab1()
        cy=[]
        for k in range(nk):
            q,ex,ey=t.tab1(); y=np.interp(E0,ex,ey); 
            if int(q[3])==1: cy.append(y)
            else: h+=hist(np.array([q[0]/1e6]),np.array([y]))
        if cy and '15' in S:
            t=Tape(S['15']); c=t.rec(); nc=int(c[4]); 
            for k in range(nc):
                q,ex,ey=t.tab1(); pr=np.interp(E0,ex,ey); t2=t.tab2(); ne=int(t2[5]); g=[t.tab1() for _ in range(ne)]; j=max([i for i,G in enumerate(g) if G[0][1]<=max(E0,g[0][0][1])] or [0]); _,x,d=g[j]; h+=cont(x/1e6,d*1e6,sum(cy)*pr)
        return h
    return None
def natural(z,f):
    """capture-weighted mix over the isotopes for which f gives a spectrum; returns spectrum, Q, covered share of the captures"""
    W=0;T=0;h=0;Q=0;Qt=0
    for a,ab,s,q in ISO[z]:
        w=ab*s; T+=w; Qt+=w*q; r=f(z,a)
        if r is None or np.sum(r)==0: continue
        h=h+w*r; W+=w; Q+=w*q
    return (h/W,Q/W,W/T,Qt/T) if W else None
CG=lambda z,a:(lambda r:None if r is None else r[0])(capgam_iso(SY[z],a))
S_Q=2.2233
