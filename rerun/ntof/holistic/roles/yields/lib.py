import numpy as np, glob, os, csv
D='/media/ucla/work/ntof_pass2/holistic/yields/'
WT=np.array([29.,37.,40.,40.]); PT=np.array([119.6,141.8,159.6,136.6]); ARM="ABCD"  # equal-rate edges of the DREAM trigger (role scint, scint/teq.py)
def load(r):
    z=np.load(f'{D}coinc/pairs_{r}.npz'); return z
def trig(P,sw=1.,sp=1.,dt=None,half=40.,shift=0.):
    """emulated triggers per arm: pairs above edges in the coincidence peak, merged within 200 ns. returns bunch,t_ms,arm,w,p"""
    out=[]
    for a in range(4):
        q=P[(P['arm']==a)&(P['w']>=sw*WT[a])&(P['p']>=sp*PT[a])]
        if not len(q): continue
        c=dt[a] if dt is not None else peak(q['dt'])
        q=q[np.abs(q['dt']-c-shift)<half]; o=np.lexsort((q['t_us'],q['bunch'])); q=q[o]
        nw=np.r_[True,(np.diff(q['bunch'])!=0)|(np.diff(q['t_us'])>.2)] if len(q) else np.zeros(0,bool); g=np.cumsum(nw)-1
        if not len(q): continue
        w=np.zeros(nw.sum(),'f4'); p=w.copy(); np.maximum.at(w,g,q['w']); np.maximum.at(p,g,q['p'])
        out.append(np.rec.fromarrays([q['bunch'][nw],q['t_us'][nw]/1e3,np.full(nw.sum(),a),w,p,q['bar'][nw],q['grp'][nw]],names='b,t,a,w,p,bar,g'))
    return np.concatenate(out) if out else np.zeros(0)
def peak(x):
    h,e=np.histogram(x,np.arange(-300,301,10)); i=h.argmax(); c=e[i]+5; return float(np.median(x[np.abs(x-c)<30]))
FL='/home/dylan/CLionProjects/MX17_Full_Geant/data/Final_evaluated_flux_Phase4_EAR2.root'; LF=19.5
def flux():
    import uproot; return uproot.open(FL)['h_flux_ear2'].to_numpy()
def Nn(lo,hi,_c={}):
    if 'v' not in _c: _c['v'],_c['e']=flux()
    v,e=_c['v'],_c['e']; a=np.clip(e[:-1],lo,hi); b=np.clip(e[1:],lo,hi); return (v*np.where(b>a,np.log(np.maximum(b,1e-12)/np.maximum(a,1e-12)),0)).sum()
def E_of_t(ms): return 5.2270e-9*(LF/(ms*1e-3))**2   # eV
def t_of_E(E): return LF*np.sqrt(5.2270e-9/E)*1e3
def g4cap(B,ew=.285,ep=2.4,arm=None,cap=None):
    """capture triggers per nominal 7e12 pulse per bin of B (ms), per arm summed; pandas table g4_cap_arms (measured Al cascade library, 5e9 neutrons 1 meV-2 eV)"""
    import pandas as pd
    d=pd.read_parquet(D+'g4_cap_arms.parquet'); d=d[(d.w>=ew*1e6)&(d.p>=ep*1e6)]
    if arm is not None: d=d[d.arm==arm]
    if cap: d=d[d.cap==cap]
    w=Nn(1e-3,2.)/5e9; n=np.histogram(t_of_E(d.E.values),B)[0]; return n*w,np.sqrt(n)*w
def shape(B,k):
    """captures per nominal pulse per time bin for sigma_rel=(25.3 meV/E)^k: k=.5 thin 1/v, k=0 black. unit: neutrons"""
    v,e=flux(); out=np.zeros(len(B)-1); s=np.exp(np.linspace(np.log(1e-5),np.log(20.),60001)); c=np.sqrt(s[1:]*s[:-1]); f=v[np.clip(np.searchsorted(e,c)-1,0,len(v)-1)]*np.log(s[1:]/s[:-1])*((c>e[0])&(c<e[-1])); f=np.where(c<e[0]*1.3,v[np.searchsorted(e,e[0]*1.3)-1]*(c/(e[0]*1.3))**2*np.log(s[1:]/s[:-1]),f)*(.0253/c)**k
    return np.histogram(t_of_E(c),B,weights=f)[0]
def prep(r,on=True,PTs=None):
    """beam bunches' triggers (signal, shifted) and protons in units of 7e12"""
    z=load(r); bl=z['bunches']; pi=dict(zip(z['ix_BunchNumber'],z['ix_PulseIntensity'])); q=np.array([pi.get(b,0) for b in bl])/7e12; k=q>.1 if on else q<.01; P=z['P']; P=P[np.isin(P['bunch'],bl[k])]
    L=P[P['t_us']>9000] if on else P; dt=[]
    for a in range(4):
        x=L['dt'][(L['arm']==a)&(L['w']>=WT[a])&(L['p']>=60)]; dt.append(peak(x) if len(x)>30 else 33.)
    return P,dt,bl[k],q[k]
