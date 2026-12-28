"""lx_sili.py OUT RUN... -- (lxplus, light) all pulses of the silicon monitor SILI: bunch, detn, tof, tflash, amp, area, fwhm + PulseIntensity"""
import sys
_a=sys.argv; exec(open('/tmp/fastdata_reduce.py').read().split("mV=.0306")[0]); sys.argv=_a
for r in map(int,_a[2:]):
    try:
        P=[];I=[]
        for i,fl in enumerate(url(r)):
            f=uproot.open(XF('root://eospublic.cern.ch/'+fl))
            if 'SILI' not in f: continue
            t=f['SILI']; b=[x for x in('BunchNumber','detn','tof','tflash','amp','area','fwhm','PulseIntensity') if x in t.keys()]; d=t.arrays(b,library='np'); P.append(np.rec.fromarrays([d[x] for x in b],names=b)); k=f['PKUP'].arrays(['BunchNumber','PulseIntensity'],library='np'); I.append(np.c_[k['BunchNumber'],k['PulseIntensity']])
        P=np.concatenate(P); np.savez_compressed(f'{_a[1]}/sili_{r}.npz',P=P,I=np.concatenate(I)); print(r,len(P),b,flush=True)
    except Exception as e: print(r,'FAIL',repr(e)[:200],flush=True)
