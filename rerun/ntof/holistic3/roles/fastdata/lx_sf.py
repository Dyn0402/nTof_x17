"""lx_sf.py OUT -- (lxplus, light) silicon monitor: pulses 0.1-100 us after the flash and slow counts (1.37-4.32 ms), per run; 2021 flux run and 2026 runs"""
import sys
_a=sys.argv; exec(open('/tmp/fastdata_reduce.py').read().split("mV=.0306")[0]); sys.argv=_a
def one(files,r):
    P=[];S=np.zeros(9);q=0;n=0
    for fl in files:
        f=uproot.open(XF('root://eospublic.cern.ch/'+fl)); ks={x.split(';')[0] for x in f.keys()}
        if 'SILI' not in ks: continue
        k=f['PKUP'].arrays(['BunchNumber','PulseIntensity'],library='np'); u,i=np.unique(k['BunchNumber'],return_index=True); I=k['PulseIntensity'][i].astype(float); g=I>1e12; q+=I[g].sum()/7e12; n+=g.sum()
        for d in f['SILI'].iterate(['BunchNumber','detn','tof','tflash','amp','area','fwhm'],library='np',step_size=3000000):
            ok=np.isin(d['BunchNumber'],u[g]); x=d['tof']-d['tflash']; s=ok&(x>1.37e6)&(x<4.32e6); S+=np.bincount(d['detn'][s].astype(int),minlength=9)[:9]; m=ok&(x>100)&(x<1e5); P.append(np.rec.fromarrays([d['detn'][m].astype('i1'),x[m].astype('f4'),d['tflash'][m].astype('f4'),d['amp'][m].astype('f4'),d['area'][m].astype('f4'),d['fwhm'][m].astype('f4'),d['BunchNumber'][m].astype('i4')],names='d,x,tf,a,ar,w,b'))
    np.savez_compressed(f'{_a[1]}/sf_{r}.npz',P=np.concatenate(P),S=S,q=q,n=n); print(r,n,round(q),S[1:5],flush=True)
fs=client.FileSystem('root://eospublic.cern.ch')
L=[(r,[f'/eos/experiment/ntof/data/rootfiles/2021/ear2/run{r}.root']) for r in(211780,211785,211790,211795,211800,211805,211810,211815,211820,211828,211833,211838,211842,211844,211847,211848,212380,212392,212401)]
for r,f in L:
    if not fs.stat(f[0])[0].ok: print(r,'none'); continue
    try: one(f,r)
    except Exception as e: print(r,'FAIL',repr(e)[:150],flush=True)
for r in(224540,224548,224570,224640,224672,224700,224345,224563,224603,224636,224654,224703,224451):
    try: one(url(r),r)
    except Exception as e: print(r,'FAIL',repr(e)[:150],flush=True)
print('DONE')
