"""ll.py -- shared code of the light fit: simulated rows (sim/*_light.f32), data spectra, response model  mV = k L/(1+c L), L = Birks light + kC x Cherenkov path, normalised to 1 per MeV for a 1 MeV electron; resolution sigma/L = sqrt(a^2/L + b^2)."""
import numpy as np,pandas as pd,glob,os,sys
E='/media/ucla/work/ntof_pass2/holistic2/escale/'; H='/media/ucla/work/ntof_pass2/holistic3/xs/nosheet/escale/'; O='/media/ucla/work/ntof_pass2/holistic/'; ARM='ABCD'; SIM={0:3,1:1,2:0,3:2}; BARS=[a+b for a in ARM for b in'12']
KMU=dict(A1=38.55,A2=42.87,C1=71.22,C2=68.25,D1=45.64,D2=58.01)
K0=dict(A1=40.,A2=43.,B1=95.,B2=62.,C1=80.,C2=70.,D1=53.,D2=70.)
ET=pd.read_csv(O+'scint/edges_final.csv'); EP={r.ch:r.T_mV for r in ET[ET.kind=='plastic'].itertuples()}; EW={r.ch:r.T_mV for r in ET[ET.kind=='wall'].itertuples()}
KW=dict(A1=83.,A2=91,A3=89,A4=86,B1=116,B2=127,B3=134,B4=127,C1=112,C2=125,C3=118,C4=134,D1=127,D2=127,D3=138,D4=80)
D2='/media/dylan/data/x17/holistic2/'; POSE=os.environ.get('POSE','r')      # 12B sample: r = pose (10,4.5), q6 = pose (6,0) with the right decay points (yield's c1-c4), old = round 1 (points outside the capsule, void)
B12=dict(r=D2+'escale/sim/r[1-4]',q6=D2+'yield/sim/c[1-4]',ns=H+'simns/r[1-4]')
def sim(*tags):
    R=[];n=0
    for t in tags:
        for f in sorted(glob.glob((B12[POSE] if t.startswith('b12') else E+f'sim/{t}')+'_light.f32')):
            nf=f.replace('_light.f32','_n.txt')
            if not os.path.exists(nf): continue
            a=np.fromfile(f,'f4'); a=a[:len(a)//29*29].reshape(-1,29); R.append(a); n+=int(open(nf).read())
    return (np.concatenate(R) if R else np.zeros((0,29),'f4')),n
def bars(a,arms=None,which='LR',emin=.05):
    """plastic rows (E,q,C,u,v,w,Eh,other E, arm, row) of the chosen simulated arms and bars"""
    o=[]
    for s in which:
        i=3 if s=='L' else 10; j=13-i; k=a[:,i]>emin
        if arms is not None: k&=np.isin(a[:,1],arms)
        x=a[k]; e=x[:,i]; o.append(np.stack([e,x[:,i+1],x[:,i+2],x[:,i+3]/e,x[:,i+4]/e,x[:,i+5]/e,x[:,i+6],x[:,j],x[:,1],np.where(k)[0]],1))
    return np.concatenate(o)
Q1,C1=.952,2.35   # Birks light and Cherenkov path of a stopping 1 MeV electron (set by norm())
def light(x,birks=1.,kC=0.):
    q=x[:,0]+birks*(x[:,1]-x[:,0]); return (q+kC*x[:,2])/(1+birks*(Q1-1)+kC*C1)
SK=1.4   # skewness of the photon statistics in units of sigma/mean: 1 = Poisson, 2 = exponential single-photon response
def smear(L,z,a,b,sk=None,n=0.):
    """Pearson-III photon statistics (mean L, variance a^2 L, skewness SK x a/sqrt(L)); b adds a relative width in quadrature"""
    L=np.maximum(L,1e-4); r=np.sqrt(a*a/L+b*b+(n/L)**2) if n else np.sqrt(a*a/L+b*b); g=np.clip((SK if sk is None else sk)*r,1e-3,2.); return L*np.maximum(1+r*(2/g)*(np.maximum(g/6*(z-g/6)+1,0)**3-1),0)
mv=lambda L,k,c:k*L/(1+c*L)
inv=lambda m,k,c:m/k/(1-c*m/k)
def hist(m,edges,nz=1,w=None): return np.histogram(m,edges,weights=w)[0]/nz
def nnls2(y,v,T):
    """non-negative weighted fit y = sum c_i T_i, returns coefficients, chi2"""
    from scipy.optimize import nnls
    s=1/np.sqrt(v); c,r=nnls((np.asarray(T)*s).T,y*s); return c,r*r
