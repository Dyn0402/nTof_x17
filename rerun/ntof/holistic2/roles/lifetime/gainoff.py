"""gainoff.py -- gain of each plastic in beam windows (45-79 ms) relative to beam-off, from the cosmic spectrum above 13 MeV: model G: spectrum shifted by gain g, model N: spectrum scaled by s. Needs unbinned E in mV-like units. Saturated bars: use mV below 0.93 of the largest amplitude. -> gainoff.csv"""
import numpy as np,glob,pandas as pd
from ev import mV_of
B=[[] for _ in range(8)];O=[[] for _ in range(8)];Zr=[[] for _ in range(8)];Lb=Lo=Lz=0.
for f in sorted(glob.glob('ev/2*.npz')):
    r=int(f[3:9]); z=np.load(f)
    if 'T' in z.files:
        T=z['T']; T=T[(T['ctl']==0)&(T['t']>30)&(T['t']<79)&(T['E']>8)]; Lb+=len(z['bn'])*.049
        for i in range(8): B[i].append(T['E'][T['a']*2+T['bar']==i])
        if 'Z' in z.files and len(z['ZB']):
            Lz+=len(z['ZB'])*.08; T=z['Z']
            for i in range(8): Zr[i].append(T['E'][(T['a']*2+T['bar']==i)&(T['E']>3.3)])
    elif r>=224608 and r not in(224622,224627,224651,224658,224706) and 'Z' in z.files:
        T=z['Z']; Lo+=len(z['bn'])*.08
        for i in range(8): O[i].append(T['E'][(T['a']*2+T['bar']==i)&(T['E']>3.3)])
rows=[]
for i in range(8):
    a,b=i//2,i%2; mv=lambda e:mV_of(a,b,np.concatenate(e).astype(float)); vb,vo,vz=mv(B[i]),mv(O[i]),mv(Zr[i]); lo=mV_of(a,b,13.5); hi=min(vo.max()*.93,mV_of(a,b,40.)); ed=np.geomspace(lo,hi,11); nb=np.histogram(vb,ed)[0]
    def nll(g,s):
        m=np.histogram(vo*g,ed)[0]*s*Lb/Lo; m=np.maximum(m,.5); v=nb+m*s*Lb/Lo; return ((nb-m)**2/np.maximum(v,1)).sum()
    G=np.arange(.9,1.4,.005); cg=np.array([nll(g,1.) for g in G]); S=np.arange(.7,2.2,.01); cs=np.array([nll(1.,s) for s in S]); kg=cg<cg.min()+1; ks=cs<cs.min()+1
    rows.append(dict(bar='ABCD'[a]+str(b+1),lo_mV=lo,hi_mV=hi,n_beam=nb.sum(),g=G[kg].mean(),eg=np.ptp(G[kg])/2+.0025,chi_g=cg.min(),s=S[ks].mean(),es=np.ptp(S[ks])/2+.005,chi_s=cs.min(),chi_1=nll(1.,1.),ndf=9,n_max_mV=vo.max(),b_max_mV=vb.max()))
R=pd.DataFrame(rows); R.to_csv('gainoff.csv',index=False); print(R.round(3).to_string()); print('sum chi2: gain',R.chi_g.sum().round(1),'scale',R.chi_s.sum().round(1),'none',R.chi_1.sum().round(1),'ndf',R.ndf.sum())
