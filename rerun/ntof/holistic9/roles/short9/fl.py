from ear2_beam import flux; import numpy as np
n,e=flux.per_pulse(); c=np.sqrt(e[1:]*e[:-1])/1e6
for a,b in((1,10),(10.2,20),(13.5,20),(20,30),(30,50),(50,100),(100,200),(200,1000)): print(a,b,'%.3g'%n[(c>a)&(c<b)].sum())
