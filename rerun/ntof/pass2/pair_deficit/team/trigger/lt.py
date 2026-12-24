import xio,uproot,time
for r in ('224640','224650','224660','224700'):
    try:
        u=f'root://eospublic.cern.ch//eos/experiment/ntof/processing/official/done/run{r}.root'; t0=time.time(); x=xio.XF(u); f=uproot.open(x); print(r,x.n/1e9,[(k,f[k].num_entries) for k in f.keys() if hasattr(f[k],'num_entries')],time.time()-t0)
        t=f['PSSA']; print({k:t[k].compressed_bytes/1e6 for k in t.keys()}); break
    except Exception as e: print(r,repr(e)[:150])
