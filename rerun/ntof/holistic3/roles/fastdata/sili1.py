import glob,numpy as np
P=[];nb=0
for f in sorted(glob.glob('sili/sili_*.npz')):
    r=int(f[-10:-4]); 
    if r<224500: continue
    z=np.load(f); p=z['P']; I=z['I']; I=I[I[:,1]>5e11]; nb+=I[:,1].sum()/7e12; P.append(p)
P=np.concatenate(P); x=P['tof']-P['tflash']; print('nominal pulses',nb)
for d in(1,2,3,4):
    s=(P['detn']==d); a=P['amp']*.0306; q=s&(x>1e5)&(x<5e7); print(d,'slow amp quantiles mV',np.quantile(a[q],[.02,.1,.25,.5,.75,.9,.98]).round(0),'fwhm',np.median(P['fwhm'][q]).round(0)); 
    H=np.histogram2d(x[s],a[s],[[150,200,250,300,350,400,450,500,600,700,850,1000,1400,2000,2800,3600,5000,1e4,3e4],[0,50,100,200,300,400,500,600,700,800,1000,1200,1400,1700,3000]])[0]; print(H.astype(int))
    print('flash amp',np.median(a[s&(np.abs(x)<100)]),'fwhm',np.median(P['fwhm'][s&(np.abs(x)<100)]))
