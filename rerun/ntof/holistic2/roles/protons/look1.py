import numpy as np,pandas as pd,glob
B=pd.concat([pd.read_csv(f) for f in sorted(glob.glob('bct/beam_intensity_2026-07-2[5-7].csv'))]).sort_values('unix_ts')
z=np.load('one/one_224566.npz'); t=z['P_psTime']/1e9; print(t[0],B.unix_ts.min(),B.unix_ts.max())
import datetime; print(datetime.datetime.utcfromtimestamp(t[0]),z['P_date'][0],z['P_time'][0])
u=B.unix_ts.to_numpy(); v=B.intensity_e10.to_numpy(); i=np.clip(np.searchsorted(u,t),1,len(u)-1); i=np.where(abs(u[i]-t)<abs(u[i-1]-t),i,i-1)
p=z['P_PulseIntensity']/1e10
for off in (0,): d=u[i]-t; print('dt',np.percentile(d,[0,1,50,99,100])); m=(abs(d)<.6)&(p>100); r=v[i][m]/p[m]; print(m.sum(),'ratio BCT477/PI',np.percentile(r,[0,1,16,50,84,99,100]))
print(np.c_[p[:8],v[i][:8],d[:8]])
for r in (224566,222860):
    z=np.load(f'one/one_{r}.npz'); a=z['amp'];tof=z['tof'];tf=z['tflash'];dn=z['detn']; print(r,'tof range',tof.min(),tof.max(),'tflash',np.unique(tf)[:5],len(z['P_BunchNumber']))
    for lo,hi in ((1e4,1e5),(1e5,1e6),(1e6,5e6),(5e6,2e7),(2e7,1e8)):
        m=(tof>lo)&(tof<hi)
        for d in (1,): h,_=np.histogram(a[m&(dn==d)],bins=np.arange(0,20001,500)); print(lo,hi,d,h)
    print('neg/zero area',np.histogram(z['fwhm'],bins=np.arange(0,1500,100))[0], 'satu',np.unique(z['satuflag'],return_counts=True))
