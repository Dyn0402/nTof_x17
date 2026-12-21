import os, sys, numpy as np
REPO='/home/dylan/PycharmProjects/nTof_x17'
sys.path.insert(0, os.path.join(REPO,'rerun','calib','phimap','map1'))
import angles_cv as AC
WD=os.environ.get('WORK_DATA','/media/ucla/work')
TT=os.path.join(WD,'claude-jobs','twotrack')
runs={'run1':('mx17_det3_saturday_scan_6-27-26','sat_det3'),
      'run2':('mx17_det3_p2_det1_overnight_6-27-26','c26__mx17_det3_p2_det1_overnight_6-27-26__long_run_p2_det1_sanity_check__mx17_3')}
s68=lambda a: np.percentile(np.abs(a-np.median(a)),68)
for r,(d,key) in runs.items():
    base=os.path.join(TT,'paper1_eff_twotrack','angles',d)
    npz=[os.path.join(dp,f) for dp,_,fs in os.walk(base) for f in fs if f=='per_event.npz' and 'mx17_3' in dp]
    print(r, npz)
    if not npz: continue
    new=AC.paper_events(key, npz=npz[0], variant='cv')
    for p in 'xy':
        e=new[p]; dm=np.degrees(np.arctan(e.fit.values)-np.arctan(e.ref.values)); d1=np.degrees(np.arctan(e.fit_npz.values)-np.arctan(e.ref.values))
        for lab,dd in (('map1',dm),('pass1',d1)):
            dd=dd-np.median(dd); print(f'  {p} {lab}: s68 all {s68(dd):.3f}  s68 |d|<=5 {s68(dd[np.abs(dd)<=5]):.3f}  n {len(dd)}')
