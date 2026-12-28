"""sabs.py -- silicon monitor: counts/slow counts against flux file x ENDF 6Li(n,t) (isotropic detection ASSUMED), 2021 and 2026, and turn-on of the monitor after the flash -> sabs.csv"""
import sys,glob,numpy as np,pandas as pd; sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic2/yield/')
from endf6 import T; from ear2_beam import flux
from sfast import x_of,TR,R
n,e=flux.per_pulse(); c=np.sqrt(np.maximum(e[1:]*e[:-1],1e-30))/1e6; t=T('xs/003_Li_006.endf'); print(sorted(k for k in t.S if k[0]==3)[:20]); mt=105 if (3,105) in t.S else 107; E,s=t.xs(mt); y=np.interp(c,E,s)*n
f=lambda a,b:np.interp(b,e[1:]/1e6,np.cumsum(y))-np.interp(a,e[1:]/1e6,np.cumsum(y)); slow=f(1e-7,1e-6)
A=R[R.thr==.45].groupby(['per','lo','hi'])[['n','slow']].sum(); A['meas']=A.n/A.slow; A['file']=[f(k[1],k[2])/slow for k in A.index]; A['meas/file']=A.meas/A['file']; A.to_csv('sabs.csv'); print(A['meas/file'].unstack(0).round(3).to_string()); print(A['file'].unstack(0)['2026'].to_string())
ED=np.r_[200:1500:50,1500:4000:250]
for lab,g in(('2021',lambda r:r<220000),('2026',lambda r:r>224500)):
    h=0;S=0
    for q in glob.glob('sf/sf_*.npz'):
        r=int(q[-10:-4]); z=np.load(q)
        if not g(r) or z['q']<100 or z['S'].sum()==0: continue
        P=z['P']; tr=np.array([0]+[TR[r,d] for d in(1,2,3,4)]); a=P['a']/tr[P['d']]; h=h+np.histogram(P['x'][a>.45],ED)[0]; S+=z['S'].sum()
    print(lab,'counts per ns per 1e9 slow:',[(int(a),round(v,1)) for a,v in zip(ED[:-1],h/np.diff(ED)/S*1e6)])
