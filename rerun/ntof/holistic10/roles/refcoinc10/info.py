import sys; src=open('/media/ucla/work/ntof_pass2/holistic3/flight/xio.py').read(); exec(src); import numpy as np
for r in map(int,sys.argv[1:]):
    try:
        u=url(r); f=uproot.open(XF('root://eospublic.cern.ch/'+u[0])); ix=f['index'].arrays(library='np'); p=ix['PulseIntensity']; print(r,len(u),u[0][-60:],'bunches',len(p),'with beam',(p>1e11).sum(),{k:f[k].num_entries for k in('PSSA','PSSC','WALA','WALC') if k in f},'keys',list(ix)[:12])
    except Exception as e: print(r,repr(e)[:100])
