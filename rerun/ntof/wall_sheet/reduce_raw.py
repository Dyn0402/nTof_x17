"""reduce_raw.py <raw file> <out.parquet> -- pulses of the SiPM wall and plastics in one raw stream1 file, read on lxplus (May: WALT/WALB/SCIN; July: WALA..D/PSS*).
mV = counts x 0.0077 for every channel: a relative scale, the true full scale differs between channels and periods. Same finder for both periods: per zero-suppressed block, baseline = median of the first 200 samples, boxcar smoothing, local maxima."""
import sys,numpy as np,pandas as pd
from ntof_raw import iter_banks,parse_modh,parse_eveh,parse_acqc
from scipy.ndimage import maximum_filter1d,uniform_filter1d
O=[];ev=0;info={};S={};bun=[]
for off,tag,ver,pl in iter_banks(sys.argv[1]):
    if tag=='EVEH': h=parse_eveh(pl); ev+=1; bun.append(h['words'][1]); tl={}
    if tag!='ACQC': continue
    d,c,b=parse_acqc(pl); fam=d[:3]
    k=(d,c); s=info.setdefault(k,[0,0,0,0]); s[0]+=1; s[1]+=len(b); s[2]+=sum(len(x[1]) for x in b); s[3]=max([s[3]]+[int(x[0]) for x in b])
    if d[:4] in('PKUP','SILI','GBOX','RAMP','MX17') : continue
    if fam not in('WAL','SCI','PSS'): continue
    sm,sep=(16,150) if fam=='WAL' else (3,30)
    for st,y in b:
        if st<300000 or st>20000000 or len(y)<300: continue                 # after the flash block, > 0.3 ms
        y=y.astype('f4'); y=(y-np.median(y[:200])); y=y if fam=='WAL' else -y
        if y.max()<65: continue
        u=uniform_filter1d(y,sm); m=(u==maximum_filter1d(u,2*sep+1))&(u>(65 if fam=='WAL' else 65))   # 65 counts = 2 mV at 504 mV full scale
        for i in np.nonzero(m)[0]:
            j=slice(max(0,i-sm),i+sm+1); a=y[j].max(); lo=max(0,i-120); r=u[lo:i+1]; t50=lo+np.nonzero(r>u[i]*.5)[0][0]
            O.append((ev,d,c,st-259+t50,a*.0077,u[i]*.0077,float(y[max(0,i-60):i+200].sum())*.0077))
D=pd.DataFrame(O,columns=['ev','det','ch','t','mV','mVs','q']); D.det=D.det.astype('category'); D.to_parquet(sys.argv[2],index=False)
print(sys.argv[1].split('/')[-1],ev,len(D),bun[:2])
if len(sys.argv)>3:
    for k,v in sorted(info.items()): print(k,v, 'maxt ms %.2f'%(v[3]/1e6))
