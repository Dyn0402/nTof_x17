"""Triggers per pulse vs time since flash (beam-on) from trigtime; beam-off runs' trigger rate. -> stdout"""
import pandas as pd,numpy as np,glob
fs=sorted(glob.glob('/media/ucla/work/ntof_pass2/ana/trigtime/trigtime_*.parquet'));E=[0,1,2,5,10,15,20,25,30,40,50,60,70,75,80,90];H=0;nb=0;R=[]
for f in fs:
    d=pd.read_parquet(f)
    if 'matched' not in d or not len(d): continue
    b=d[d.bunch>0]; k=b.bunch.nunique(); q=b[~b.is_flash.fillna(False).astype(bool)]
    if not k: continue
    h=np.histogram(q.t_dream_ns.dropna()/1e6,E)[0]; H=H+h; nb+=k; R.append((f.split('trigtime_')[-1][:-8],k,len(q)/k,h[7:].sum()/k))
R=pd.DataFrame(R,columns=['sub','bunches','trig_per_bunch','late25_per_bunch']);print(R.iloc[::25].to_string());print(nb)
for i in range(len(E)-1): print(f'{E[i]}-{E[i+1]} ms: {H[i]/nb:.3f}/bunch = {H[i]/nb/(E[i+1]-E[i])*1e3:.0f} Hz')
