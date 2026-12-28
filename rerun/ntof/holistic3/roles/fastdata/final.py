"""final.py -- fast part measured / predicted for the B4C runs: toy over all errors -> final.csv
N: mean of absolute and capsule-relative normalisation at 3.3 MeV; errors stat+none 40, normalisation 30, July energy scale 30. slow share 0.42+-.06, 80 atoms at full overlap +-10 %; whole beam 155 atoms +-11 % ; direction of the shift free; frame CFRP thickness: three assumptions."""
import numpy as np,pandas as pd
P=pd.read_csv('pred2.csv'); r=np.random.default_rng(3); n=40000; ang=r.choice([158,90,0],n); sh=np.clip(r.normal(.42,.06,n),.1,.95); N=332+r.normal(0,40,n)+r.normal(0,30,n)+r.normal(0,30,n); O=[]
col={k:np.zeros(n) for k in('disc','ring','plate')}
for a in(158,90,0):
    p=P[P.ang==a].sort_values('slow'); m=ang==a
    for k in col: col[k][m]=np.interp(sh[m],p.slow,p[k])
for lab,ring in(('no carbon in the frame',0*sh),('frame 1.5 mm, 8 mm wide',col['ring']),('frame 1.5 mm, wide',col['plate']),('frame 3 mm, wide',2*col['plate'])):
    pred=(col['disc']+ring)*(1+r.normal(0,.11,n)); s=80*sh*(1+r.normal(0,.1,n)); f=(N-s)/pred; q=np.quantile(f,[.16,.5,.84]); O.append(dict(frame=lab,fast_pred=np.median(pred),slow=np.median(s),ratio=q[1],lo=q[0],hi=q[2],p_below_1=(f<1).mean(),p_above_197=(f>1.97).mean()))
F=pd.DataFrame(O); F.to_csv('final.csv',index=False); print(F.round(2).to_string())
