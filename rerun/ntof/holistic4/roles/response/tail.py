"""tail.py -- the lead's question in numbers: counts at 7-9 MeV over counts at 5-7 MeV, same bar, run 224457 (before production) and 224570 (production), 1-20 ms after removing 12B, and 7-9/3-7 ; old response (compression at fixed mV) and tube law. -> tail.csv, early_curve.npz"""
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()): from early2 import *
def cnt(run,b,m,per,E,t0,t1):
    z=np.load(H3+f'ref3/room2/r_{run}.npz'); u,v=np.searchsorted(z['TE'],[t0,t1]); return np.diff(np.interp(m(np.array(E,float),b,per),z['AE'],np.r_[0,np.cumsum(z['H_'+b][u:v].sum(0))]))
O=[]
for t0,t1 in((1.,20.),(20.,79.)):
    for nm,m in(('old',mold),('new',mnew())):
        for run,per in((224457,'3He'),(224570,'prod')):
            for b in BARS: n=cnt(run,b,m,per,[3,5,7,9],t0,t1); O.append(dict(t=f'{t0:.0f}-{t1:.0f} ms',resp=nm,run=run,bar=b,n79=n[2],tail=n[2]/n[1],e=np.sqrt(1/max(n[2],1)+1/n[1])*n[2]/n[1]))
O=pd.DataFrame(O); O.to_csv('tail.csv',index=False); print(O.pivot(index=['t','resp','run'],columns='bar',values='tail').round(3).to_string()); print(O.pivot(index=['t','resp','run'],columns='bar',values='e').round(3).to_string())
