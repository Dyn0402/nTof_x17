"""conv.py -- yields/coinc/pairs_<run>.npz -> trg2/<run>.parquet: one row per (bunch, arm, trigger candidate) with the 4 group sums, both bars (mV), protons.
Pair kept when |dt - peak(arm)| < 40 ns, w >= 20 mV, p >= 90 mV; candidates of one arm within 100 ns are merged.  Also the accidental window (dt - peak in 200..280 ns) as ctl=1."""
import numpy as np,pandas as pd,glob,os
os.makedirs('trg2',exist_ok=True)
for f in sorted(glob.glob('../yields/coinc/pairs_2?????.npz')):
    r=f[-10:-4]; o=f'trg2/{r}.parquet'
    if os.path.exists(o): continue
    try: z=np.load(f,allow_pickle=True); P=z['P']; b=z['bunches']
    except Exception as e: print(r,e); continue
    pi=dict(zip(z['pk_BunchNumber'],z['pk_PulseIntensity'])); out=[]
    for a in range(4):
        x=P[(P['arm']==a)&(P['w']>=20)&(P['p']>=90)]
        if len(x)<20: continue
        h,e=np.histogram(x['dt'],np.arange(-200,201,10)); c=e[h.argmax()]+5; c=np.median(x['dt'][abs(x['dt']-c)<20]) if len(x)>=1000 else (31.3 if int(r)>224500 else c)
        for ctl,lo,hi in((0,-40,40),(1,200,280)):
            y=x[(x['dt']-c>=lo)&(x['dt']-c<hi)]; o_=np.lexsort((y['t_us'],y['bunch'])); y=y[o_]; k=y['bunch']*1e6+y['t_us'].astype('f8'); i=np.r_[0,np.cumsum(np.diff(k)>.1)]; n=i[-1]+1 if len(y) else 0
            if not n: continue
            d=dict(bunch=np.zeros(n,'i4'),t=np.zeros(n,'f4')); d['bunch'][i]=y['bunch']; d['t'][i]=y['t_us']/1e3
            for g in range(4): v=np.zeros(n,'f4'); m=y['grp']==g; np.maximum.at(v,i[m],y['w'][m]); d[f'g{g}']=v
            for q in(1,2): v=np.zeros(n,'f4'); m=y['bar']==q; np.maximum.at(v,i[m],y['p'][m]); d[f'p{q}']=v
            d=pd.DataFrame(d); d['arm']=np.int8(a); d['ctl']=np.int8(ctl); out.append(d)
    if not out: print(r,'empty'); pd.DataFrame().to_parquet(o); continue
    D=pd.concat(out,ignore_index=True); D['run']=int(r); D.to_parquet(o,index=False); pd.DataFrame(dict(run=int(r),bunch=b,q=[pi.get(i,np.nan) for i in b])).to_parquet(f'trg2/{r}_b.parquet',index=False); print(r,len(b),len(D),round(c,1),flush=True)
