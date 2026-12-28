"""describe.py -- the table of beam_description.md: particles at 19.5 m per 7e12 p by species and energy decade, r < 22 mm, 22-50 mm, 5-150 cm. -> beam_table.csv, beam_table.md
Neutrons in the beam: published file, corrected to 2026 (x0.96 below 0.1 eV, x0.98 above); penumbra share from the straight-line transport; outside: hall_g4 (above 1 keV, station_ours_shielding.csv) or hall_s2 (below 1 keV, at the floor, r < 450 cm)."""
import numpy as np,pandas as pd,flux_compare as X
S=np.load('source/S2_beam.npy'); k=(1950.-1847.)/S['uz']; r=10*np.hypot(S['x']+k*S['ux'],S['y']+k*S['uy']); n=S['pdg']==2112; Q=pd.read_parquet('source/S2_full.parquet'); Q=Q[~Q.inbeam]; T=pd.read_csv('station_ours_shielding.csv'); f=X.F['published file']; ph=pd.read_csv('beam_photons.csv',index_col=0)
def g(v,e=None): 
    if v==0: return '0'
    s=f'{v:.1e}'.replace('e+0','e').replace('e+','e'); return s if e is None else s+f' ± {100*e/v:.0f} %'
rows=[]
for k in range(-9,3):
    lo,hi=10.**k,10.**(k+1); m=(X.ec>=lo*1e6)&(X.ec<hi*1e6); tot=(np.nan_to_num(f)*X.dl)[m].sum()*(.96 if hi<=1.01e-7 else .98); q=n&(S['E']>=lo)&(S['E']<hi); p=S['w'][q&(r>22)].sum()/max(S['w'][q].sum(),1e-9)
    t=T[(T.sp=='n')&(T.E_MeV==f'1e{k}..1e{k+1}')]; unc='5–10 %' if 1<=lo<=10 else ''
    if k>=-3: t=t.iloc[0]; b=t['r22-50']; be=t.e22; o=t['r50-500']+t['r500-1500']; oe=np.hypot(t.e50,t.e500); so='simulated'
    else: b=tot*p; be=None; w=Q.w[(Q.pdg==2112)&(Q.E>=lo)&(Q.E<hi)]; o=w.sum(); oe=np.sqrt((w**2).sum()); so='simulated, at the floor'
    rows.append(dict(particle='neutron',energy=f'1e{k}–1e{k+1} MeV',r0_22=tot*(1-p),s0='measured' if hi<=101 else ('measured to 200 MeV, then simulated'),r22_50=b,e22=be,outside=o,eo=oe,s1=so))
for lab,keys,e in(('0.1–1 MeV',ph.index[:3],-1),('1–10 MeV',ph.index[3:7],0),('10–100 MeV',ph.index[7:9],1),('0.1–1 GeV',ph.index[9:10],2)):
    t=T[(T.sp=='gamma')&(T.E_MeV==f'1e{e}..1e{e+1}')].iloc[0]; rows.append(dict(particle='photon, prompt (< 1 µs)',energy=lab,r0_22=ph.loc[keys].iloc[:,:2].sum().sum(),s0='simulated',r22_50=t['r22-50'],e22=t.e22,outside=t['r50-500']+t['r500-1500'],eo=np.hypot(t.e50,t.e500),s1='simulated'))
    w=Q[(Q.pdg==22)&(Q.t>1000)&(Q.E>=10.**e)&(Q.E<10.**(e+1))].w; rows.append(dict(particle='photon, later than 1 µs',energy=lab,r0_22=ph.loc[keys].iloc[:,2:-1].sum().sum(),s0='simulated',r22_50=np.nan,e22=None,outside=w.sum(),eo=np.sqrt((w**2).sum()),s1='simulated, at the floor'))
for s in('p','e-','e+','pi+','pi-','mu+','mu-','ion'):
    t=T[(T.sp==s)&(T.E_MeV.isin(['1e0..1e1','1e1..1e2','1e2..1e3','1e3..1e4']))]; z=lambda c:float(t[c].sum()); e=lambda c:float(np.sqrt((t[c]**2).sum())); rows.append(dict(particle=s,energy='> 1 MeV, all',r0_22=z('r0-22'),e0=e('e0'),s0='simulated',r22_50=z('r22-50'),e22=e('e22'),outside=z('r50-500')+z('r500-1500'),eo=np.hypot(e('e50'),e('e500')),s1='simulated'))
R=pd.DataFrame(rows); R.to_csv('beam_table.csv',index=False); L=['| particle | energy | r < 22 mm | status | 22–50 mm | outside (to 1.5 m, or the floor to 4.5 m) | status of the last two |','|---|---|---|---|---|---|---|']
for _,q in R.iterrows(): L.append(f"| {q.particle} | {q.energy} | {g(q.r0_22,q.e0 if q.e0==q.e0 and q.e0 else None) if q.r0_22 else '< 100'} | {q.s0} | {'–' if q.r22_50!=q.r22_50 else (g(q.r22_50,q.e22 if q.e22==q.e22 else None) if q.r22_50 else '< 100')} | {g(q.outside,q.eo) if q.outside else '< 100'} | {q.s1} |")
open('beam_table.md','w').write('\n'.join(L)); print('\n'.join(L))
