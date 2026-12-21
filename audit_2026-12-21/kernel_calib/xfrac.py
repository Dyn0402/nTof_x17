# Charge fractions on +-1, +-2 strips for a Gaussian footprint averaged over a uniform track offset (X view, no RC).
import numpy as np
from scipy.stats import norm
P=0.78
def frac(off,s,d):
    lo=(d-0.5)*P-off; hi=(d+0.5)*P-off
    return norm.cdf(hi/s)-norm.cdf(lo/s)
for s in [0.25,0.30,0.35,0.40,0.45]:
    offs=np.linspace(-0.39,0.39,2001)
    f0=frac(offs,s,0); r1=(frac(offs,s,1)+frac(offs,s,-1))/2/f0
    r2=(frac(offs,s,2)+frac(offs,s,-2))/2/f0
    print(f"sigma {s:.2f}: <n1/lead> {r1.mean():.3f}  <n2/lead> {r2.mean():.3f}  <n2>/<n1> {r2.mean()/r1.mean():.3f}")
