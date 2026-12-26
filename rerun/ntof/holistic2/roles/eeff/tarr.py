"""tarr.py -- response of t_arr_ns for tracks displaced in time: gated pointing tracks of A / C in triggers fired by another arm, with exactly one wall-group hit of the own arm at the place of the track, -1000..1000 ns, none within 15 ns of the trigger.
W_eff = effective width of a cut in t_arr for tracks that come at random.  Slices of time since flash."""
from lib import *; from cr2 import mask_tag
import cross
L=[]
for s in SUBS:
    if RUN[s]<84: continue
    k=pd.read_parquet(f'cache/k/{s}.parquet',columns=['ev','arm','ms','gated','point_like','p0_x','d_x','p0_z','d_z','t_arr_ns','dca_source_mm','t0_railed']); k=k[k.gated&~k.point_like&k.arm.isin(['A','C'])]; k=k.merge(pd.read_parquet(f'cache/t/{s}.parquet',columns=['ev','trig_A','trig_C','ded','flags']).rename(columns={'flags':'fl'}),on='ev'); h=pd.read_parquet(f'cache/h/{s}.parquet')
    for a in 'AC':
        d=k[(k.arm==a)&~k['trig_'+a]&k.fl].copy(); u=((239.6+92.4)*(1 if a=='A' else -1)-d.p0_z)/d.d_z; d['m']=mask_tag(a,(d.p0_x+u*d.d_x).to_numpy()); W=cross.walls(h[(h.arm==a)&(h.ctl==0)&h.ev.isin(d.ev)]); W=W[W.wm>15]
        x=d.merge(W[['ev','g','x']],on='ev'); x=x[((2**x.g.astype(int)).to_numpy()&x.m.to_numpy())>0]; n=x.groupby(['ev','t_arr_ns']).x.transform('size'); near=x.groupby(['ev','t_arr_ns']).x.transform(lambda v:v.abs().min()); L.append(x[(n==1)&(near>25)].assign(si=SI[s]))
d=pd.concat(L); d.to_parquet('cache/tarr.parquet')
for a in 'AC':
    g=d[(d.arm==a)]; print(a,len(g)); e=np.arange(-1000,1001,100)
    H=np.histogram2d(g.x,g.t_arr_ns,[e,np.r_[-1e4,-300,-200,-150,-100,-50,0,50,100,150,200,300,400,500,1e4]])[0]; print(pd.DataFrame(H.astype(int),index=e[:-1],columns=[-9999,-300,-200,-150,-100,-50,0,50,100,150,200,300,400,500]).to_string())
