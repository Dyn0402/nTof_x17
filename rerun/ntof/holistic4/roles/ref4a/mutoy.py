"""mutoy.py -- are A1 and A2 straight above 5 MeV? Toy without 12B: beam-off muons (cos^2 theta, 1/cos-free flat Earth) through a vertical bar 200 x 450 x 20 mm, Landau energy loss (Bethe most probable value at ~4 GeV, xi = .0767*rho*x MeV), light width of the table. Quantiles above 3.6 MeV (gamma scale) of A1, A2, B2 with a wall pulse, data over toy. -> mutoy.csv"""
import sys,numpy as np,pandas as pd; from scipy.stats import landau
H=float(sys.argv[1]) if len(sys.argv)>1 else 450.; U=200.; T=20.; rng=np.random.default_rng(1); N=6_000_000
D=pd.read_parquet('mu_ev.parquet'); st=pd.read_csv('/media/ucla/work/ntof_pass2/holistic2/escale/stage1.csv'); kg=st[st['sample'].isin(['Cs 0.48','Y 0.70','Y 1.61'])].groupby('bar').k.mean()
def toy(pw,wallgap=60.):
    c=rng.random(N)**(1/(pw+1.)); ph=rng.random(N)*2*np.pi; s=np.sqrt(1-c*c); d=np.stack([s*np.cos(ph),-c,s*np.sin(ph)],1)   # y up, z = thickness; intensity cos^pw per solid angle
    # uniform points in a sphere's cross section are replaced by a uniform disc normal to d
    R=np.hypot(np.hypot(U,H),T)/2; a=R*np.sqrt(rng.random(N)); b=rng.random(N)*2*np.pi; e1=np.stack([c*np.cos(ph),s,c*np.sin(ph)],1); e2=np.stack([-np.sin(ph),0*ph,np.cos(ph)],1); o=e1*(a*np.cos(b))[:,None]+e2*(a*np.sin(b))[:,None]
    h=np.array([U,H,T])/2; dd=np.where(np.abs(d)<1e-9,1e-9,d); t1=(-h-o)/dd; t2=(h-o)/dd; lo=np.minimum(t1,t2).max(1); hi=np.maximum(t1,t2).min(1); L=np.clip(hi-lo,0,None)
    tw=(-wallgap-o[:,2])/dd[:,2]; pt=o+d*tw[:,None]; w=(np.abs(pt[:,0])<220)&(np.abs(pt[:,1])<225); m=(L>1.)&w; x=L[m]/10*1.032; xi=.0767*x; mpv=xi*(np.log(2*.511e6*1.0/64.7*1)+np.log(xi*1e6/64.7)+.2-2*np.log(28.816*np.sqrt(1.032*.5414)/64.7)-1+0) # density-saturated: ln(2 m xi/(hbar w_p)^2)+j
    mpv=xi*(np.log(2*.511e6*xi*1e6/(28.816*np.sqrt(1.032*.5414))**2)+.2); e=mpv+xi*(landau.rvs(size=m.sum(),random_state=2)+.2228); e=np.minimum(e,mpv+40*xi); return e*(1+rng.normal(size=m.sum())*np.hypot(.2/np.sqrt(e.clip(.3)),.08))
Q=(20,40,60,75,85,92); R=[]
for pw in(1.6,2.,2.4):
    e=toy(pw); e=e[e>3.6]; q=np.percentile(e,Q)
    for b in('A1','A2','B2','B1','D1','D2'):
        x=D.mv[(D.bar==b)&(D.w>1)&(D.other<20)].to_numpy()/kg[b]/(1.0 if b[0]!='A' else 1.); x=x[x>3.6]; R.append(dict(cos_power=pw,bar=b,**{f'E{v:.1f}':np.percentile(x,p)/v for p,v in zip(Q,q)}))
R=pd.DataFrame(R); pd.set_option('display.width',200); print(H,len(e)); 
for pw,g in R.groupby('cos_power'): print(g.dropna(axis=1).round(3).to_string(index=False))
R.to_csv('mutoy.csv',index=False)
