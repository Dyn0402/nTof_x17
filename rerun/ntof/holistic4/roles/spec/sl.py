"""sl.py -- shared code of role spec: late wall x plastic spectra per leading bar, data (40-74 ms, cosmics subtracted, xs/meas.py inputs) and Geant4 without the sheet (xs/nosheet/sim), with free response (k,c,a,b)."""
import glob,json,os,numpy as np,pandas as pd
from ntof_calorimetry import scint_cal as S
X='/media/ucla/work/ntof_pass2/holistic3/xs/'; YD='/media/ucla/work/ntof_pass2/holistic2/yield/'; ARM='ABCD'; G4={'D':0,'B':1,'A':2,'C':3}; BARS=[a+b for a in ARM for b in'12']; HERE='/media/ucla/work/ntof_pass2/holistic4/spec/'
NEW=pd.read_csv(X+'nosheet/escale/tables/plastic.csv').set_index('bar')
EDG={b:S.edge(b) for b in BARS}; EW={a:np.array([S.edge(f'W{a}{g}') for g in(1,2,3,4)]) for a in ARM}
W0={'field':dict(plastic=9062.,liquid=19611.,lsvessel=7499.,wall=2266.,chamber=616.)}; _f=pd.read_csv(X+'nosheet/far/fit_ns.csv').set_index('src').decays; W0['fit']={k:_f.get(k,0.) for k in W0['field']}
_D=pd.read_parquet(YD+'cache40.parquet'); _C=pd.read_parquet(YD+'cos.parquet'); _X=json.load(open(YD+'expo.json'))
def _q():
    f0=HERE+'q.csv'
    if not os.path.exists(f0):
        r=[]
        for f in sorted(glob.glob('/media/ucla/work/ntof_pass2/holistic/scint/cand2/*.parquet')): z=pd.read_parquet(f,columns=['bunch','ppp','run']); g=z.groupby('bunch').ppp.first(); r.append((int(z.run.iloc[0]),g.sum()*1e10/7e12,len(g)))
        pd.DataFrame(r,columns=['run','q','nb']).to_csv(f0,index=False)
    return pd.read_csv(f0)
Q=_q()
def dsel(bar,half=None,t0=40.,t1=74.,wf=1.15,beam=True):
    """data amplitudes of the leading bar, cosmic amplitudes, cosmic weight, nominal pulses"""
    a=ARM.index(bar[0]); i=bar[1]; j=str(3-int(i)); lim=wf*EW[bar[0]]; D=_D[(_D.arm==a)&(_D.t>t0)&(_D.t<t1)]; q=Q
    if half is not None: D=D[D.run%2==half]; q=Q[Q.run%2==half]
    f=lambda d:d['p'+i][(d['p'+i]/EDG[bar]>d['p'+j]/EDG[bar[0]+j])&(d[['s0','s1','s2','s3']].to_numpy()>=lim).any(1)].to_numpy()
    return f(D),f(_C[_C.arm==a]),q.nb.sum()*(t1-t0)/_X['cos_live_ms'],q.q.sum()
_S={}
def ssim(tag):
    if tag not in _S:
        n=0;A=[]
        for f in sorted(glob.glob(X+f'nosheet/sim/{tag}_[0-9]_n.txt')): n+=int(open(f).read()); A.append(pd.read_parquet(f[:-6]+'_arms.parquet',columns=['event','arm','g0','g1','g2','g3','pL','pR']))
        _S[tag]=(pd.concat(A),n)
    return _S[tag]
KW=8
def srow(tag,bar,wf=1.15,seed=3):
    """leading-bar deposits [MeV] of simulated events with a wall group above wf x edge (smeared, KW draws), number of decays x KW, normal numbers"""
    a=bar[0]; x,n=ssim(tag); x=x[x.arm==G4[a]]; r=np.random.default_rng(seed); W=np.concatenate([np.stack([S.smear_wall_mV(x[f'g{i}'].to_numpy(float),f'{a}{i+1}',r) for i in range(4)],1) for _ in range(KW)]); ok=(W>=wf*EW[a]).any(1); u,v=('pL','pR') if bar[1]=='1' else('pR','pL'); E=np.tile(x[u].to_numpy(float),KW); O=np.tile(x[v].to_numpy(float),KW); ko=EDG[a+str(3-int(bar[1]))]; m=ok&(E>.3)&(E/S.ED.edge_MeV_e[bar]>O/S.ED.edge_MeV_e[a+str(3-int(bar[1]))]); return E[m],r.normal(size=m.sum()),n*KW
def resp(E,z,k,c,a,b,t=1.): L=S._pearson(E*S.LE*t,z,a,b); return k*L/(1+c*L)
def acc_lead(tag,bar,ed,p,rows=None,**kw):
    E,z,n=rows or srow(tag,bar,**kw); return np.histogram(resp(E,z,*p),ed)[0]/n
TF=lambda t0=40.,t1=74.:np.exp(-t0/29.14)-np.exp(-t1/29.14)
