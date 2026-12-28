"""ndisc2.py -- replaces ndisc.py (ring normalisation was wrong there, no-target error was the same for all cuts). 12B decays/pulse of disc+frame, and prediction at the disc-beam distance given by the 478 keV share. -> ndisc2.csv, pred2.csv
measured: x, none; simulated: acceptance; assumed: frame 1.5 mm CFRP, r 34-42 or wider; disc r 32"""
import numpy as np,pandas as pd,io,contextlib
with contextlib.redirect_stdout(io.StringIO()):
    import beamden as B
S=pd.read_csv('split.csv'); S=S[(S.cfg=='B4C')&(S.sel=='all')&(S.t0==6)]; A=pd.read_csv('accept.csv').groupby(['sample','cut']).p1000.sum().unstack(0); A.index=A.index.astype(str)
NO={'3.3':(.160,.015),'4':(.170,.017),'5':(.178,.025),'6':(.171,.034),'7':(.165,.06)}; rows=[]
for ref in('3Hew','prod'):
    s=S[S.ref==ref].copy(); s.index=s.cut.astype(str).str.replace('.0','',regex=False)
    for c,(n,en) in NO.items():
        cap=A.loc[c,['capsule (10,4.5)','capsule (6,0)']].mean()/1e3; d=A.loc[c,'disc centre fast']/1e3; x,ex,A12=s.loc[c,['x','ex','A12']].astype(float); xd=x-n-.006; e=np.hypot(np.hypot(ex,en),.006); rows.append(dict(ref=ref,cut=c,xdisc=xd,e=e,N_abs=xd*A12/d,eN=e*A12/d,N_rel=xd*970*cap/d))
R=pd.DataFrame(rows); R.to_csv('ndisc2.csv',index=False); print(R.round(3).to_string())
O=pd.read_csv('overlap.csv'); D=B.dens(19.475,(0,0),1.,0.); P=[]
for (a,d),o in O.set_index(['ang','d']).iterrows():
    px,pz=d*np.cos(np.radians(a)),d*np.sin(np.radians(a)); wide=(D*(np.hypot(B.GX-px,B.GZ-pz)>34)).sum()*.16
    P.append(dict(ang=a,d=d,slow=o.slow,disc=155*o.fast,ring=236*o.fast_ring,plate=236*wide,s11B=80*o.slow))
P=pd.DataFrame(P)
for r in('ring','plate'): P['lo_'+r]=P.disc+P[r]+P.s11B; P['hi_'+r]=1.97*(P.disc+P[r])+P.s11B
P.to_csv('pred2.csv',index=False)
for a in(158,90,0):
    p=P[P.ang==a].sort_values('slow')
    for sh in(.35,.42,.50,.75): print(a,'slow share',sh,{k:round(float(np.interp(sh,p.slow,p[k])),0) for k in('d','disc','ring','plate','s11B','lo_ring','hi_ring','lo_plate','hi_plate')})
