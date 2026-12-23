"""tilt (t-j, scale removed) against the distance to each frame side, A C D."""
import tilt2 as t, numpy as np
for arm in 'ACD':
    l={k:np.asarray(v,float) for k,v in t.lines(arm).items()}
    for p,q in (('x','y'),('y','x')):
        r=l['t'+p]-l['j'+p]; j=l['j'+p]; ok=np.isfinite(r)&(abs(l[q])<150)&(abs(j)<.5)&(abs(r)<.35); u=l[p]; m=ok&(abs(u)<120); c=np.polyfit(j[m],r[m],1); r=r-np.polyval(c,j); o=[]
        for a,b in ((-203,-195),(-195,-185),(-185,-175),(-175,-160),(-160,-140),(-140,-100),(-100,0),(0,100),(100,140),(140,160),(160,175),(175,185),(185,195),(195,203)):
            k=ok&(u>=a)&(u<b); o.append(f'{np.median(r[k]):+.3f}±{1.25*np.std(r[k])/max(k.sum(),1)**.5:.3f}' if k.sum()>=12 else '--')
        print(arm,p,' '.join(o))
