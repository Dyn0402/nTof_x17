import fit; from fit import *
g=np.arange(1784300000,1786400000,60.); 
import glob
B=pd.concat([pd.read_csv(f,usecols=['unix_ts','intensity_e10']) for f in glob.glob('../../holistic2/protons/bct/beam_int*.csv')]).drop_duplicates('unix_ts'); B=B[B.intensity_e10>10]; I=np.histogram(B.unix_ts,np.r_[g,g[-1]+60],weights=B.intensity_e10)[0]/60/180
h=pd.read_csv('../hvscan/hvmon.csv'); 
for off in (7200,):
  h['u']=pd.to_datetime(h.t).values.astype('datetime64[s]').astype(float)-off
  for a,k,T,A in (('A',.5,10,.242),('C',.4,6,.227),('D',.7,5,.215)):
    q=qhist(I,k,T)
    for r,z in h.groupby('run'):
        z=z[z.t.notna()&z[a+'mV0'].notna()]
        if z[a+'mV0'].nunique()<3: continue
        y=-A*np.interp(z.u,g,q); s=np.polyfit(z[a+'mV0'],y,1)[0]*10; print(a,r,'UTC',pd.Timestamp(z.u.min(),unit='s').strftime('%d %Hh%M'),pd.Timestamp(z.u.max(),unit='s').strftime('%d %Hh%M'),'gain span ln %.3f..%.3f'%(y.min(),y.max()),'fake slope per 10 V %+.4f (true .35)'%s)
