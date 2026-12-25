"""cal.py -- calibration of t(wall A) - t(wall C) from ALL two-arm A-C triggers (match/flags3, no tracks asked, so independent of the 65 events except for the few that are in it). Both walls over 0.85 of the edge, plastic of at least one arm over the edge.
Offset per wall group from single-arm walls is not available, so: raw difference; peaks per run block; slewing against the smaller wall amplitude. -> cal.parquet"""
import glob,os,numpy as np,pandas as pd
O=[]
for f in sorted(glob.glob('../match/flags3/run_*.parquet')):
    n=os.path.basename(f); run=int(n.split('_')[1])
    if n.startswith('off') or run<84: continue
    d=pd.read_parquet(f,columns=['eventId','t_ns','wmv_A','tw_A','wg_A','wboth_A','pmv_A','tp_A','wmv_C','tw_C','wg_C','wboth_C','pmv_C','tp_C']); d=d[(d.wmv_A>22)&(d.wmv_C>32)&((d.pmv_A>112)|(d.pmv_C>151))&(d.t_ns>8e6)]; O.append(d.assign(f=n[:-8],run=run))
O=pd.concat(O,ignore_index=True); O['dw']=O.tw_A-O.tw_C; O.to_parquet('cal.parquet'); print(len(O))
