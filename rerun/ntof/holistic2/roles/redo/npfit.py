"""npfit.py -- the pair fraction of same_chamber_compare for the variant without points (its other tables need the all-time pass, which was not run). Run in BIG/code with X17_DROP_POINTS=1 ANA_=BIG/ana_r4np and env.sh"""
import pandas as pd; from sept26_prelim_analysis import same_chamber_compare as S
E=pd.read_parquet(S.events_path('pass1')); r=S.tof_fraction(E); F=r[1]; print(F.to_string()); d=S.events_path('pass1').parent/'cmp_pass1'; d.mkdir(exist_ok=True); F.to_csv(d/'cmp_tof_fit.csv',index=False); r[0].to_csv(d/'cmp_tof_fraction.csv',index=False)
