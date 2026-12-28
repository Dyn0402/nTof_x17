"""lx_us.py RUN NBUNCH OUT -- (lxplus, light) pulses before 60 us after the flash in all counters of one run: time after tflash, amplitude -> histograms log t (1 ns bins below 3 us kept separately) x log amp, tflash, dead time after the flash"""
import sys
_a=sys.argv; exec(open('/tmp/fastdata_reduce.py').read().split("mV=.0306")[0]); sys.argv=_a
r=int(_a[1]); NB=int(_a[2]); files=url(r)[:1]; f=uproot.open(XF('root://eospublic.cern.ch/'+files[0])); O={}; print(files,[k for k in f.keys()],flush=True)
EDG=np.r_[-2000,-500,-100,-50,0,20,40,60,100,150,200,300,400,600,800,1000,1500,2000,3000,5000,1e4,2e4,4e4,6e4]
for k in sorted(set(x.split(';')[0] for x in f.keys())):
    t=f[k]
    if not hasattr(t,'keys') or 'tof' not in t.keys() or 'tflash' not in t.keys(): continue
    n=min(t.num_entries,4000000); d=t.arrays(['BunchNumber','detn','tof','tflash','amp'],library='np',entry_stop=n); b=d['BunchNumber']; ub=np.unique(b)[:-1][:NB]; q=np.isin(b,ub); x=d['tof']-d['tflash']; q&=(x<6e4)
    for dn in np.unique(d['detn']):
        s=q&(d['detn']==dn); h=np.histogram(x[s],EDG)[0]/max(len(ub),1); aa=d['amp'][s]; tt=x[s]; med=[np.median(aa[(tt>=a)&(tt<c)])*.0306 if ((tt>=a)&(tt<c)).sum() else 0 for a,c in zip(EDG[:-1],EDG[1:])]; O[f'{k}_{dn}']=np.array([h,med]); print(k,dn,len(ub),'tflash',np.median(d['tflash'][d['detn']==dn]).round(0),'n/bunch',np.round(h,2).tolist(),'med mV',np.round(med,0).tolist(),flush=True)
np.savez(_a[3],E=EDG,**O)
