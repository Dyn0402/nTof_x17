"""redcos.py <in.root> <out stem> -- cosmic run: MeV per event and arm in the two plastic bars and the four wall groups (geometry of reduce_ev_v3.py). arm 0 D, 1 B, 2 A, 3 C."""
import sys,numpy as np,pandas as pd,uproot
T=uproot.open(sys.argv[1])['HitTree']; O=[]; s=lambda a:np.char.rstrip(a.astype(str),'\x00')
for t in T.iterate(['eventID','armID','detType','particle','u','edep'],step_size=1500000,library='np'):
    d=s(t['detType']); p=s(t['particle']); m=np.isin(d,['PlasticScint','BackScintL','BackScintR'])&np.isin(p,['e-','e+','gamma','mu-','mu+']); d=d[m]; g=np.floor((t['u'][m]+250)/25).astype(int); ch=np.where(d=='BackScintL',4,np.where(d=='BackScintR',5,np.where((g>=1)&(g<17),(g-1)//4,6))); O.append(pd.DataFrame(dict(event=t['eventID'][m],arm=t['armID'][m],ch=ch,e=t['edep'][m]/1e6)))
a=pd.concat(O).groupby(['event','arm','ch']).e.sum().unstack(fill_value=0.).reindex(columns=range(6),fill_value=0.); a.columns=['g0','g1','g2','g3','pL','pR']; a=a.reset_index().astype({c:'f4' for c in('g0','g1','g2','g3','pL','pR')}); a.to_parquet(sys.argv[2]+'_arms.parquet',index=False); print(len(a),'arms; bars above 3 MeV',int((a[['pL','pR']]>3).to_numpy().sum()))
