"""tan offset of the lines (w - k j, view perpendicular to the edge) against distance from the edge; a foil pinned at 29.6 mm at the frame that is d mm short inside must tilt drift lines by ~g'/2"""
import numpy as np,json
kw={a:json.load(open(f'/media/ucla/work/ntof_pass1/bundles/pf/{a}_E2_cos/bundle.json'))['kw'] for a in 'ACD'}
E=[12,22,34,48,65,90,130,200]
for a in 'DAC':
    z=np.load(f'lines_{a}.npz')
    for p,c in(('x','u'),('y','v')):
        j,w,u=z[f'{p}_j'],z[f'{p}_w'],z[f'{p}_{c}'];s=np.sign((j*w).sum());w=w*s;m=(np.abs(j)<.5)
        k=np.polyfit(j[m],w[m],1)
        for _ in range(4):r=w-np.polyval(k,j);m=(np.abs(j)<.5)&(np.abs(r)<4.5*np.median(np.abs(r)));k=np.polyfit(j[m],w[m],1)
        r=w-np.polyval(k,j)
        for lab,d in(('+',199.29-u),('-',199.29+u)):
            print(a,p,lab,' '.join(f'{np.median(r[q])*1e3:+5.0f}+-{1.25*np.std(np.clip(r[q],-.1,.1))/q.sum()**.5*1e3:2.0f}({q.sum()})' if (q:=m&(d>=E[i])&(d<E[i+1])).sum()>12 else '--' for i in range(7)))
print(E,'units 1e-3 tan')
