exec(open('/media/ucla/work/ntof_pass2/holistic3/flight/xio.py').read())
import json
p=url(224457); print(p[:3],len(p)); f=uproot.open(XF('root://eospublic.cern.ch/'+p[0]))
for k in f.keys():
    k=k.split(';')[0]
    if k[:3] in('WAL','PSS','LIQ'): t=f[k]; print(k,t.num_entries)
print(f['WALA'].keys()); t=f['WALA'].arrays(['BunchNumber','detn','tof','tflash','amp'],library='np',entry_stop=300000); print(np.unique(t['BunchNumber']),np.unique(t['detn'],return_counts=True),t['tof'][:10],t['amp'][:10],np.diff(t['tof'][:2000]).min())
j=json.load(open('/home/dylan/PycharmProjects/nTof_x17/mx_july_beam_qa/calib/adc_to_mv_run224524.json')); print({k:v for k,v in j.items() if k!='factors'}); print(j['factors'])
from ntof_calorimetry import scint_cal as sc; print(sc.W); print(sc.T.loc[['none','pre','prod'],['k','R','s']] if 'k' in sc.T else sc.T.head())
