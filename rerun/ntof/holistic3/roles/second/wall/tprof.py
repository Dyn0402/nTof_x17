import numpy as np,pandas as pd,sys
exec(open('wall/late.py').read().split("T=29.14")[0])
TB=[8,12,16,20,24,28,32,36,40,45,50,55,60,65,70,78]
for lo,hi in((3,9),(6.4,9)):
  q=d[(d.E>=lo)&(d.E<hi)]
  for a,b2 in zip(TB[:-1],TB[1:]):
    z=q[(q.t>=a)&(q.t<b2)]; n=len(z); h=z.hit.sum(); ac=z.acc.sum(); w=29.14*(np.exp(-a/29.14)-np.exp(-b2/29.14)); print(lo,a,b2,n,'rate/exp %.3f'%(n/Q/w),'P %.4f +- %.4f'%((h-ac)/n,h**.5/n),'acc %.4f'%(ac/n), 'arms',[round((z[z.arm==k].hit.mean()-z[z.arm==k].acc.mean()),3) for k in range(4)])
