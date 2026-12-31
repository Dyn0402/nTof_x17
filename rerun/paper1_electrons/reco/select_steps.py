"""select_steps.py RAW TH OUT -- keep events whose primary enters the drift gas within +-1.5 deg of the nominal angle in both views;
OUT_steps.parquet (ionisation clusters: x,y mm, d = distance from the mesh mm, n electrons, prim) and OUT_ev.parquet (truth).
Slopes are given as the reconstruction reports them: tan = d(strip position)/d(distance from the mesh) = -dx/dz."""
import sys, numpy as np, pandas as pd
raw,th,out=sys.argv[1],float(sys.argv[2]),sys.argv[3]
c='ev back x0 y0 z0 ux uy uz ke S Sz Szz Sx Sxz Sxx Sy Syz Syy zl vx vy vz'.split()
a=pd.read_csv(raw+'.path',sep=r'\s+',names=c); zm=a.zl.median(); G=zm-a.z0.median(); t0=np.tan(np.radians(th))
a['ent_x'],a['ent_y']=-a.ux/a.uz,-a.uy/a.uz; W=.0262
k=((-a.ent_x-t0).abs()<W)&((-a.ent_y-t0).abs()<W)
e=a[k].copy(); e['stops']=(e.zl-zm).abs()>.01; e['frac_kept']=k.mean()
D=e.S*e.Szz-e.Sz**2
for p in 'xy':
    b=(e.S*e['S'+p+'z']-e.Sz*e['S'+p])/D; m=(e['S'+p]-b*e.Sz)/e.S
    e['lin_'+p]=-b; e['mesh_'+p]=e[p+'0']+m+b*G                                  # slope and mesh crossing of the line fitted to the path
    e['rms_'+p]=np.sqrt(np.clip(e['S'+p+p]/e.S-m*e['S'+p]/e.S-b*e['S'+p+'z']/e.S,0,None)); e['exi_'+p]=-e['v'+p]/e.vz
s=pd.read_csv(raw+'_t0_clusters.csv'); s=s[(s.volume=='DriftGas')&(s.nPrimary>0)&s.eventID.isin(e.ev)&(s.time_ns<1e3)] if 'time_ns' in s else s
s=s.rename(columns={'x_mm':'x','y_mm':'y','z_mm':'z'}); s['d']=(zm-s.z).clip(0); s['prim']=s.trackID==1
s=s.rename(columns={'eventID':'ev','nPrimary':'n'})[['ev','x','y','d','n','prim']]
s.astype(dict(x='f4',y='f4',d='f4',n='i4')).to_parquet(out+'_steps.parquet',index=False); e['gap']=G; e.drop(columns=c[9:18]).to_parquet(out+'_ev.parquet',index=False)
q=s.groupby('ev').n.sum(); f=lambda v:np.degrees(np.percentile(abs(v-np.median(v)),68))
print(out.split('/')[-1],'gap %.3f kept %d (%.3f) stops %d ke %.2f  electrons med %.0f mean %.0f  delta share %.3f  s68(line-entry) %.3f s68(exit-entry) %.3f deg  path rms med %.4f mm'%(G,len(e),k.mean(),e.stops.sum(),e.ke.median(),q.median(),q.mean(),1-s[s.prim].n.sum()/s.n.sum(),f(e.lin_x-e.ent_x),f(e.exi_x-e.ent_x),e.rms_x.median()),flush=True)
