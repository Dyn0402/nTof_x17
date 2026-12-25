import xio,uproot,time
f=uproot.open(xio.XF('root://eospublic.cern.ch//eos/experiment/ntof/processing/official/done/run224640.root'))
for tr in('WALA','PSSA'):
    t=f[tr]
    for br in('tof','amp','detn','tflash','BunchNumber'):
        t0=time.time(); a=t[br].array(library='np',entry_stop=1000000); dt=time.time()-t0; b=t[br]; print(tr,br,f'{dt:.1f}s', b.num_baskets, b.compressed_bytes/t.num_entries,flush=True)
