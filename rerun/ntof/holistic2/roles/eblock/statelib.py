"""statelib.py -- read the state files.  A channel is blocked in a trigger when its sample-to-sample noise w is below max(F a med, 3.2 ADC): med = its late median, a = the pick-up of
this trigger relative to late (95th percentile over the channels of w / med, at most 1).  A blocked channel has 1.8 +- 0.3 ADC.  Without the factor a, 5 % of the late triggers of C x
(weak pick-up) looked blocked.  Variants for the systematic error: F = 0.15, 0.40."""
import numpy as np,glob,os
F,FL=.25,3.2; ROOT=os.path.dirname(os.path.abspath(__file__))
def load(f,lite=False):
    z=np.load(f); w=z['w'].astype(np.float32)/4; ok=z['ok']&~z['flash']; late=ok&(z['ms']>30); med=np.median(w[late],0) if late.sum()>50 else z['ref']
    dead=z['never']|(med<5); a=np.clip(np.percentile(w[:,~dead]/med[~dead],95,axis=1),0,1)[:,None]; r=dict(ev=z['ev'],ms=z['ms'],ok=ok,bunch=z['bunch'],I=z['I'],dead=dead,med=med,a=a[:,0]); r['W']=(w>=np.maximum(F*a*med,FL))|dead
    if not lite: r.update(w=w,lo=(w>=np.maximum(.15*a*med,FL))|dead,hi=(w>=np.maximum(.40*a*med,FL))|dead)
    return r
def keys(): return sorted({os.path.basename(f).rsplit('_',1)[0] for f in glob.glob(ROOT+'/state/run_*.npz')})
