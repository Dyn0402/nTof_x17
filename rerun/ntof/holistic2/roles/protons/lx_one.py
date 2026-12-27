import uproot,numpy as np,sys
r=sys.argv[1]; t=uproot.open(f'/eos/experiment/ntof/processing/official/done/run{r}.root')
s=t['SILI'].arrays(['BunchNumber','detn','tof','tflash','amp','area','fwhm','PulseIntensity','satuflag','pileup1'],library='np')
np.savez_compressed(f'/tmp/dneff_protons/one_{r}.npz',**s,**{'P_'+k:v for k,v in t['PKUP'].arrays(['BunchNumber','PulseIntensity','psTime','time','date','amp','area','area_0','fwhm','PSpulse','tof','satuflag'],library='np').items()})
d=t['DAQsettings'].arrays(library='pd'); print(d[d.detectorName.isin(['SILI','PKUP'])].to_string())
