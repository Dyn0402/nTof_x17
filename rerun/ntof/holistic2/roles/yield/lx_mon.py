"""lx_mon.py RUN OUT -- (lxplus) proton-monitor check: PKUP amplitude/area against PulseIntensity for every bunch, SILI pulse counts in tof windows, and the tree list. -> mon_<run>.npz"""
import sys,os,numpy as np; sys.argv,A=[sys.argv[0]],sys.argv
src=open('/tmp/dneff_yields2/lx_reduce.py').read().split("mV=.0306")[0]; exec(src)
r=int(A[1]); out=A[2]; fn=f'{out}/mon_{r}.npz'
if os.path.exists(fn): sys.exit()
R={}
for fl in url(r):
    f=uproot.open(XF('root://eospublic.cern.ch/'+fl)); ks=[k.split(';')[0] for k in f.keys()]; k=f['PKUP']; b=[x for x in k.keys()]; print(r,ks,b if len(R)==0 else '')
    for q in('BunchNumber','PulseIntensity','psTime','time','date','PSpulse','amp','area','area_0','fwhm','tof'):
        if q in b: R.setdefault(q,[]).append(k[q].array(library='np'))
    if 'SILI' in ks:
        t=f['SILI']; print('SILI',t.num_entries,t.keys()); 
        if 0<t.num_entries<4e8:
            n=t.num_entries; m=min(n,6000000); s0=(n-m)//2; x={q:t[q].array(library='np',entry_start=s0,entry_stop=s0+m) for q in('BunchNumber','detn','tof','amp')}; [R.setdefault('S_'+q,[]).append(v) for q,v in x.items()]
Z={q:np.concatenate(v) for q,v in R.items()}
if 'S_tof' in Z:
    b=Z['S_BunchNumber']; u=np.unique(b)[1:-1]; k=np.isin(b,u); H,_=np.histogramdd(np.c_[Z['S_detn'][k],np.log10(np.maximum(Z['S_tof'][k],1)),np.clip(Z['S_amp'][k],0,3999)],bins=[np.arange(-.5,9),np.arange(3,8.05,.1),np.arange(0,4001,50)]); Z={q:v for q,v in Z.items() if q[:2]!='S_'}; Z['SH']=H; Z['Su']=u
np.savez(fn,**Z)
