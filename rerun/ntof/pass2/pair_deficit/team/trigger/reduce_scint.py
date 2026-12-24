"""Per (event, arm, channel) prompt scintillator deposit of library he055e49, for trigger variants.
args: first last (file numbers). Same hit selection as same_arm_pairs.py (time<1e8 ns, no neutron/gamma). Keeps events with, in any arm, wall-group>=0.1 MIP and plastic>=0.1 MIP.
chan 0-19 = SiPM bar, 20/21 = BackScintL/R. -> scint/sNNN.parquet"""
import sys,os,time,numpy as np,pandas as pd,uproot,xio
MS,MP=.4751e6,3.3494e6
for n in range(int(sys.argv[1]),int(sys.argv[2])):
    o=f'scint/s{n:03d}.parquet'
    if os.path.exists(o): continue
    t0=time.time()
    try:
        x=xio.XF(xio.LIB+f'neutron_bg_job{n:03d}_t0.root'); t=uproot.open(x)['HitTree']; P=[]
        for a in t.iterate(['eventID','armID','detType','particle','u','edep','time'],library='np',step_size=2_000_000):
            det=a['detType'].astype(str); k=np.isin(det,['PlasticScint','BackScintL','BackScintR'])&(a['time']<1e8)
            p=a['particle'][k].astype(str); det=det[k]; g=(p!='neutron')&(p!='gamma'); u=a['u'][k][g]; det=det[g]
            ch=np.where(det=='PlasticScint',np.clip((u+250)//25,0,19),np.where(det=='BackScintL',20,21)).astype('i1')
            P.append(pd.DataFrame(dict(event=a['eventID'][k][g],arm=a['armID'][k][g].astype('i1'),chan=ch,e=a['edep'][k][g].astype('f4'),t=a['time'][k][g])))
        d=pd.concat(P); d['t0']=d.groupby(['event','arm']).t.transform('min'); d['e20']=d.e.where(d.t<d.t0+20,0)
        g=d.groupby(['event','arm','chan']).agg(e=('e','sum'),e20=('e20','sum'),t=('t','min')).reset_index()
        w=g[g.chan<20].assign(gr=lambda q:q.chan//5).groupby(['event','arm','gr']).e.sum().groupby(['event','arm']).max(); pl=g[g.chan>=20].groupby(['event','arm']).e.max()
        j=pd.concat([w,pl],axis=1,keys=['w','p']).dropna(); ev=j[(j.w>=.1*MS)&(j.p>=.1*MP)].index.get_level_values(0).unique()
        g=g[g.event.isin(ev)]; g['fn']=np.int16(n); g.to_parquet(o,index=False)
        print(n,len(ev),f'{time.time()-t0:.0f}s {x.got/1e6:.0f}MB',flush=True)
    except Exception as e: print(n,'ERR',repr(e)[:200],flush=True)
