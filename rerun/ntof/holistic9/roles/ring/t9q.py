import numpy as np
def wq(x,w,p): i=np.argsort(x); c=np.cumsum(w[i]); return [round(float(x[i][np.searchsorted(c,q*c[-1])]),2) for q in p]
