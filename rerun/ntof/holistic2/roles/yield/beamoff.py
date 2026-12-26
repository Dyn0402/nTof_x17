"""beamoff.py -- arm rates against the offset (dx, dz) of the fast beam from the capsule axis, by folding the acceptance map (azim_legs, cells of azimuth x height) with the 12B points of each offset. Data: decays per arm of arms2 (plastic > 3.3 MeV). -> beamoff.csv"""
import numpy as np,pandas as pd,uproot,sys
from azim import loc,POSE,AX
D='/media/dylan/data/x17/holistic2/yield/gen/data/'; yA=np.array([-35,-34,-33,-31,-29,-27,-25,-23,-21,-20,20,21,23,25,27,29,31,33,35,37,39,40,51.]); rA=np.array([0,3.803,5.287,7.206,8.48,9.375,9.994,10.386,10.6,10.6,10.6,10.6,10.386,9.994,9.375,8.48,7.206,5.747,4.708,4.015,3.621,3.5,3.5]); rC=rA+np.where(rA>0,.9,0)
f=uproot.open(D+'ear2_profile_july2021_L19.3.root'); b=f['bands'].arrays(library='np'); v,e=uproot.open(D+'Final_evaluated_flux_Phase4_EAR2.root')['h_flux_ear2'].to_numpy(); c=np.sqrt(np.maximum(e[1:]*e[:-1],1e-30)); du=np.log(e[1:]/np.maximum(e[:-1],1e-9)); H=0;w0=0
for i,lo,hi in zip(b['band'],b['e_lo'],b['e_hi']):
    m=(c>max(lo,1.4e7))&(c<min(hi,1e8)); w=(v*du)[m].sum()
    if w>0: h,x,z=f[f'prof_{i:03d}'].to_numpy(); h=np.clip(h,0,None); H=H+w*h/h.sum(); w0+=w
H=H/w0; X=10*x; Z=10*z; print('beam mean x z',(H.sum(1)*(X[1:]+X[:-1])/2).sum().round(2),(H.sum(0)*(Z[1:]+Z[:-1])/2).sum().round(2))
rng=np.random.default_rng(3); n=3_000_000; y=rng.uniform(POSE[1]-45,POSE[1]+60,n); ph=rng.uniform(0,2*np.pi,n); s=rng.uniform(-34.9,50.9,n); u=rng.uniform(0,1,n)   # uniform points in the wrap: weight = area element
r0,r1=np.interp(s,yA,rA)+.01,np.interp(s,yA,rC)-.01; r=np.sqrt(r0**2+u*np.maximum(r1**2-r0**2,0)); wv=np.maximum(r1**2-r0**2,0); e1=np.cross([0,0,1.],AX); e1/=np.linalg.norm(e1); e1=e1 if e1[0]>0 else -e1; e2=np.cross(e1,AX); e2=e2 if e2[2]>0 else -e2
P=POSE[:3]+s[:,None]*AX+r[:,None]*(np.cos(ph)[:,None]*e1+np.sin(ph)[:,None]*e2); sl,rl,pl=loc(P); PB=(pl//15).astype(int); ZB=np.clip(((sl+35)//12).astype(int),0,6); cell=PB*7+ZB
def dens(dx,dz): i=np.searchsorted(X,P[:,0]-(POSE[0]+dx))-1; j=np.searchsorted(Z,P[:,2]-(POSE[2]+dz))-1; ok=(i>=0)&(j>=0)&(i<H.shape[0])&(j<H.shape[1]); o=np.zeros(n); o[ok]=H[i[ok],j[ok]]; return o*wv
L=pd.read_parquet('/media/dylan/data/x17/holistic2/yield/azim_legs.parquet',columns=['arm','s','phi']); lc=(L.phi//15).astype(int).to_numpy()*7+np.clip(((L.s+35)//12).astype(int).to_numpy(),0,6)
w=dens(6,0); g=np.bincount(cell,w,168)/w.sum(); ACC=np.stack([np.bincount(lc[L.arm.to_numpy()==k],minlength=168)/1e7/np.maximum(g,1e-9) for k in(2,1,3,0)],1); ACC[g<1e-5]=0
if __name__=='__main__':
    A=pd.read_csv('arms2_right_tables.csv'); A=A[(A.bar=='arm')&(A.sel=='even')&(A.E.astype(str)=='3.3')].set_index('arm').N.reindex(list('ABCD')).to_numpy(); O=[]; base=g@ACC
    for dx in range(0,21,2):
        for dz in range(-6,19,2): q=dens(dx,dz); y0=q.sum(); h=np.bincount(cell,q,168)/y0; t=h@ACC; rel=t/base; N=A/rel; O.append(dict(dx=dx,dz=dz,column=y0/w.sum(),mx=(q@P[:,0])/y0,mz=(q@P[:,2])/y0,**{'r'+a:v for a,v in zip('ABCD',rel)},N=N.mean(),rms=N.std(ddof=1)/N.mean(),ADBC=(N[0]+N[3])/(N[1]+N[2])))
    O=pd.DataFrame(O); O.to_csv('beamoff.csv',index=False); print('input N',A.round(0)); print('rms of decays over the arms'); print(O.pivot(index='dz',columns='dx',values='rms').round(3).to_string()); print('column rel.'); print(O.pivot(index='dz',columns='dx',values='column').round(2).to_string()); print(O.sort_values('rms').head(8).round(3).to_string())
