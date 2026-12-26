"""fetch.py PART -- raw PSA pulses (one partial file) and DREAM time stamps (decoded_root, FEU 01 and, as a check, another FEU for the first tag) of the picked sub-runs -> raw/"""
from cm import *; import uproot,time,numpy as np,pandas as pd
os.makedirs('raw',exist_ok=True); P=pd.read_csv('pick.csv')
for i,p in P.iterrows():
    if i%2!=int(sys.argv[1]): continue
    o=f'raw/{p.key}.psa.parquet'; t0=time.time()
    if not os.path.exists(o):
        x=XF(p.file); f=uproot.open(x); R=[]
        for j,t in enumerate([a+b for a in('WAL','PSS','LIQ') for b in 'ABCD']):
            if t not in f: continue
            prefetch(x,[f[t][k] for k in ['BunchNumber','detn','tflash','tof','amp','psTime']]); d=pd.DataFrame(f[t].arrays(['BunchNumber','detn','tflash','tof','amp','psTime'],library='np')); d['det']=j; R.append(d.astype({'BunchNumber':'int32','detn':'int8','amp':'f4','det':'int8'}))
        R=pd.concat(R); R.to_parquet(o); print(p.key,len(R),R.BunchNumber.min(),R.BunchNumber.max(),x.got//10**6,'MB',round(time.time()-t0),'s',flush=True)
    o=f'raw/{p.key}.dream.parquet'
    if not os.path.exists(o):
        run,sub=p.key[:p.key.index('_',4)],p.key[p.key.index('_',4)+1:]; d=f'{EOS}/runs/{run}/{sub}/decoded_root'; T={}; R=[]
        for n,z in sorted(ls(d)):
            if n.endswith('.root'): T.setdefault('_'.join(n.split('datrun_')[1].split('_')[:3]),[]).append(n)
        for k,(tag,l) in enumerate(T.items()):
            for n in l[-1:]+(l[:1] if k==0 else []):    # last FEU of each tag (match used the first)
                try: x=XF(d+'/'+n); q=uproot.open(x)['nt']; prefetch(x,[q['eventId'],q['timestamp']]); a=q.arrays(['eventId','timestamp'],library='np')
                except Exception as e: print('FAIL',n,repr(e)[:120]); continue
                R.append(pd.DataFrame(dict(eventId=a['eventId'].astype('int64'),ts=a['timestamp'].astype('int64'),tag=tag,feu=n[-7:-5])))
        R=pd.concat(R); R.to_parquet(o); print(p.key,'dream',len(R),len(T),round(time.time()-t0),'s',flush=True)
