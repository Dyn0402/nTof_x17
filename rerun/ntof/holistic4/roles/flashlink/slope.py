"""slope.py <tags>: linear slope of the simulated charge with height, per 10 cm, |v| < 180 mm; error = scatter of the four chambers / 2."""
import sys,numpy as np; from red import load
for t in sys.argv[1:]:
    H=load(t)[1]; y=np.arange(36)-17.5; o=[]
    for k in('hV','hVf'):
        c=[np.polyfit(y,h[4:40]/h[4:40].mean(),1)[0]*10 for h in H[k]]; o.append(f"{k} {np.mean(c):+.3f}+-{np.std(c,ddof=1)/2:.3f} (DBAC {np.round(c,2).tolist()})")
    print(t,*o)
