"""tmpl.py -- pulse templates of A and C (x template drives both views): rise, width, tail; and the recorded X-ray points: mean pulse of the central strip in A (pt_A.npz)"""
import sys; sys.path.insert(0,'/home/dylan/PycharmProjects/nTof_x17'); import numpy as np; from wft.calib import CalibrationBundle as CB
for a in 'AC':
    b=CB.load(f'/media/ucla/work/ntof_pass1/bundles/pf/{a}_E2_beam'); T=b.template if hasattr(b,'template') else None
    k=[n for n in dir(b) if 'tm' in n.lower() or 'tgrid' in n.lower()]; g=np.asarray(b.grid); print(a,k)
    t=b.templates if hasattr(b,'templates') else b.tmpl; t=t if isinstance(t,dict) else {'x':t}
    for p in t:
        y=np.asarray(t[p],float); y=y/y.max(); i=y.argmax(); f=lambda v,s:np.interp(v,*( (y[:i+1],g[:i+1]) if s<0 else (y[i:][::-1],g[i:][::-1]))); print(a,p,'peak at %.0f'%g[i],'rise 10-90 %.0f'%(f(.9,-1)-f(.1,-1)),'FWHM %.0f'%(f(.5,1)-f(.5,-1)),'fall to 10 %% after peak %.0f'%(f(.1,1)-g[i]))
