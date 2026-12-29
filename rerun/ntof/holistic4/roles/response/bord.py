"""c1a.py -- pulse height at fixed rate per proton for runs from 15 to 20 July, own reader, first N entries of each tree. -> c1a.csv, bord_hist.npz"""
import os
exec(open('/media/ucla/work/ntof_pass2/holistic3/flight/xio.py').read())
import datetime as dt,pandas as pd; N=int(os.environ["NE"]); AE=np.r_[np.geomspace(4,3000,501)]; O=[];HH={}
KR=np.array([700,300,130,55.])
for r in [int(x) for x in sys.argv[1:]]:
  try:
    x=XF('root://eospublic.cern.ch/'+url(r)[0]); f=uproot.open(x); ix=f['index'].arrays(['BunchNumber','PulseIntensity'],library='np'); I=dict(zip(ix['BunchNumber'].tolist(),ix['PulseIntensity'].tolist())); pk=f['PKUP'].arrays(['BunchNumber','psTime'],library='np'); ts=pk['psTime'][pk['psTime']>1e17]/1e9; loc=lambda t:dt.datetime.fromtimestamp(t,dt.timezone(dt.timedelta(hours=2))).strftime('%d %H:%M'); d0=f['DAQsettings'].arrays(['detectorName','detectorNumber','fullScalemV'],library='np'); FS={(n[3],int(k)):s/65536 for n,k,s in zip(d0['detectorName'],d0['detectorNumber'],d0['fullScalemV']) if n.startswith('PSS')}
    NB=0;print(r,loc(ts.min()) if len(ts) else '-',loc(ts.max()) if len(ts) else '-','protons median %.2e'%np.median(list(I.values())),flush=True)
    for a in 'ABCD':
        t=f['PSS'+a]; n=min(N,t.num_entries); BR=['BunchNumber','detn','tof','tflash','amp']; L=[]
        for b in BR: X=t[b]; off=np.asarray(X.entry_offsets); j1=np.searchsorted(off,n,'left'); L+=[(int(X.member('fBasketSeek')[j]),int(X.member('fBasketBytes')[j])) for j in range(min(j1,X.member('fWriteBasket')))]
        NB+=sum(v[1] for v in L); x.pre(L); d=t.arrays(BR,library='np',entry_stop=n); B=d['BunchNumber']; last=B[-1]; good=(B!=last)|(n==t.num_entries); u=np.unique(B[good]); q=sum(I.get(b,0) for b in u.tolist())/7e12; mt=pd.Series(d['tflash']).groupby(B).median(); ms=(d['tof']-mt.reindex(B).to_numpy())/1e6; m=good&(ms>2)&(ms<11)
        for k in(1,2):
            v=d['amp'][m&(d['detn']==k)]*FS[a,k]; h=np.histogram(v,AE)[0]; HH[f'{r}_{a}{k}']=h; c=np.sort(v)[::-1]; o=dict(run=r,t0=loc(ts.min()) if len(ts) else '',bar=f'{a}{k}',Q=q,nb=len(u),n=len(v),fs=FS[a,k])
            for K in KR: o[f'm{K:.0f}']=c[int(K*q)] if q>1 and len(c)>int(K*q) else np.nan
            O.append(o)
    print(r,'MB',NB//1000000,flush=True)
  except Exception as e: print(r,'ERR',repr(e)[:200],flush=True)
O=pd.DataFrame(O); O.to_csv(f'bord_{sys.argv[1]}.csv',index=False); np.savez(f'bord_hist_{sys.argv[1]}.npz',AE=AE,**HH); pd.set_option('display.width',220); print(O.pivot(index='run',columns='bar',values='m300').round(1)); print(O.pivot(index='run',columns='bar',values='Q').round(1))
