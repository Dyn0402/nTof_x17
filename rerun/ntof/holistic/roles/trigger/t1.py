import xio,uproot,time
x=xio.XF('root://eospublic.cern.ch//eos/experiment/ntof/processing/official/done/run224640.root'); f=uproot.open(x)
print({k:f[k].num_entries for k in f.keys(cycle=False) if hasattr(f[k],'num_entries')})
for k in ():
    if k in f: print(k,f[k].keys()); print(f[k].arrays(entry_stop=2,library='pd').T.to_string())
t=f['PSSC'];t0=time.time();B=['BunchNumber','detn','tof','tflash','amp'];b=t['tof'];print('baskets',b.num_baskets)
x.prefetch(t,B,0,8_000_000);print(time.time()-t0,x.got/1e6);a=t.arrays(B,library='np',entry_stop=8_000_000);print(time.time()-t0,x.got/1e6,len(set(a['BunchNumber'])))
