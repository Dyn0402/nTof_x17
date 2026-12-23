"""vT.py -- does the line velocity move against T from place to place? cells 40 mm (A,C) from the two-chamber lines; T from the all-cosmics map at the line's own position.
v_ang per class of map T. slope dln v/dln T: gap at fixed voltage -b/(1+b); gas -1; charge loss 0. Also the direct product gap per class."""
from fl import *; import gap_lines as GL; from scipy.interpolate import RegularGridInterpolator as RI
z=np.load(H/'map2.npz'); C=z['C']; rng=np.random.default_rng(2)
R=__import__('pandas').read_csv(R/'rerun/ntof/pass2/gaps/results/gap_lines.csv').set_index(['arm','view'])
for arm in 'ACD':
    D=GL.load(arm); G=fitter(arm); T0=z[f'{arm}_T']; bad=(abs(z[f'{arm}_Tx']-z[f'{arm}_Ty'])>120)|(T0<450)|(T0>1450); T0=np.where(bad,np.nan,T0)
    for p in 'xy':
        d=D[p]; a=np.digitize(d['v'],np.arange(-200,201,25.))-1; b=np.digitize(d['u'],np.arange(-200,201,25.))-1; ok=(a>=0)&(a<16)&(b>=0)&(b<16)
        Tm=np.where(ok,T0[np.clip(a,0,15),np.clip(b,0,15)],np.nan); ok&=np.isfinite(Tm); nq=8 if arm!='D' else 3
        e=np.quantile(Tm[ok],np.linspace(0,1,nq+1)); e[-1]+=1; q=R.loc[(arm,p)]; f=q.v_ang/q.kappa   # v_ang = kappa*kw/<1/v>
        r=[]
        for i in range(nq):
            k=np.flatnonzero(ok&(Tm>=e[i])&(Tm<e[i+1])); kp=GL.kappa(d['j'][k],d['w'][k]); er=np.std([GL.kappa(d['j'][x],d['w'][x]) for x in (rng.choice(k,len(k)) for _ in range(30))])
            T=G.fit(med(d['S'][k]))[1]; Te=np.std([G.fit(med(d['S'][rng.choice(k,len(k))]))[1] for _ in range(15)]); r.append((len(k),Tm[k].mean(),T,Te,kp*f,er*f,kp*f*T/1e3/(q.T_box*q.v_ang/1e3/q.dur)))
        r=np.array(r); s,c=np.polyfit(np.log(r[:,2]),np.log(r[:,4]),1,w=r[:,4]/r[:,5],cov='unscaled'); chi=np.sum(((np.log(r[:,4])-np.polyval(s,np.log(r[:,2])))*r[:,4]/r[:,5])**2)
        print(arm,p,'dlnv/dlnT = %.2f +- %.2f'%(s[0],c[0,0]**.5),'chi2 %.0f/%d'%(chi,nq-2),'\n   n, Tmap, T, Terr, v, verr, gap\n',r.round(2))
