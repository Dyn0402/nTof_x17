"""runs.py -- per-run table from trg/: emulated triggers per nominal pulse (7e12 p; beam-off: per window) in time windows, per arm, plus wall/plastic singles -> runs.csv"""
from lib import *; import pandas as pd
WIN=[(1,2),(2,4),(4,8),(8,12),(12,18),(18,25),(25,40),(40,60),(60,79)]
def cfg(r):
    for a,b,c in((224264,224354,'no target'),(224355,224449,'Marex'),(224450,224454,'B4C'),(224455,224800,'3He')):
        if a<=r<=b: return c
rows=[]
for f in sorted(glob.glob(D+'trg/*.npz')):
    r=int(os.path.basename(f)[:-4]); z=np.load(f); T,S=z['T'],z['S']; on=bool(z['on']); Q=z['q'].sum() if on else len(z['b']); d=dict(run=r,cfg=cfg(r) if on else 'beam-off',date=int(z['date']),time=int(z['time']),nb=len(z['b']),Q=Q,tmax=float(z['tmax']),mean_q=float(z['q'].mean()))
    for i,a in enumerate(ARM): d['dt'+a]=z['dt'][i]
    for lo,hi in WIN:
        v=e=0
        for i,a in enumerate(ARM):
            k=((T['a']==i)&(T['t']>=lo)&(T['t']<hi)).sum(); s=((S['a']==i)&(S['t']>=lo)&(S['t']<hi)).sum(); ok=float(z['tmax'])>=min(hi,79)-.5
            d[f'n{a}_{lo}']=(k-s)/Q if ok else np.nan; v+=(k-s)/Q; e+=(k+s)/Q**2
        d[f'n_{lo}']=v if ok else np.nan; d[f'e_{lo}']=e**.5 if ok else np.nan
    rows.append(d)
R=pd.DataFrame(rows); R.to_csv(D+'runs.csv',index=False); pd.set_option('display.width',250)
if __name__=='__main__': print(R[['run','cfg','date','nb','Q','tmax','mean_q']+[f'n_{lo}' for lo,_ in WIN]+['e_12','e_25']+[f'n{a}_25' for a in ARM]].round(2).to_string())
