import xio,uproot,numpy as np,sys
for r in sys.argv[1:]:
    try:
        f=uproot.open(xio.XF(f'root://eospublic.cern.ch//eos/experiment/ntof/processing/official/done/run{r}.root')); i=f['index'].arrays(['BunchNumber','PulseIntensity','PSpulse'],library='np'); p=i['PulseIntensity']
        a=f['WALA'].arrays(['BunchNumber','tof','tflash','amp','detn'],library='np',entry_stop=200000); t=a['tof']-a['tflash']
        print(r,'n',len(p),'int q',np.percentile(p,[5,25,50,75,95])/1e12,'WALA',f['WALA'].num_entries,'PSSA',f['PSSA'].num_entries,'bunches in first 200k',len(np.unique(a['BunchNumber'])),'tof',np.percentile(a['tof'],[0,1,50,99,100])/1e6,'tflash',np.unique(a['tflash'])[:3], 'sorted',(np.diff(a['BunchNumber'])>=0).all(), [t for t in np.unique(i['PSpulse'])][:4], flush=True)
    except Exception as e: print(r,repr(e)[:200])
