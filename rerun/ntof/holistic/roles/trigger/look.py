import numpy as np,sys
from busy import load,busy
k,D,a=load(sys.argv[1]); _,c=busy(k,D,197.,2,293.,99,0,1,8.)
for b in np.unique(k//1e9)[5:11]:
    m=(k//1e9==b); t=(k[m]-b*1e9)/1e3; f=c[m]; r=a[m]; acc=(D[D//1e9==b]-b*1e9)/1e3
    # intervals of 'hold' = stage-1 live but rejected
    s=''.join('.' if x&1 else ('A' if y else 'x') for x,y in zip(f,r)); h=[]; st=None
    for ti,x,y in zip(t,f,r):
        if x&1: continue
        if not y: st=st or ti; en=ti
        elif st: h.append((round(st),round(en),round(ti))); st=None
    print(int(b),'acc',acc[:28].round(0).astype(int).tolist()); print('   hold(first rejected,last rejected,next accepted)',h[:12])
