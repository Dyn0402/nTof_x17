"""pw.py -- refit of data = P direct + W wandered + edge with systematics: beam shape from own 478 keV monitor, 3 % per bin, bins from 1 or 3.6 ms; also extra death rate form exp(-d delay)."""
import os
exec(open('/media/ucla/work/ntof_pass2/holistic5/slow/wfit.py').read().split("if __name__")[0]); os.chdir('/media/ucla/work/ntof_pass2/holistic5/ref5a')
tc=np.sqrt(T[:-1]*T[1:]); mon=np.interp(np.log(tc),np.log([4.2,5.9,7.9,9.9,12.4,15.4,18.4]),[1.055,1.027,.973,.945,.923,.90,.90]); mon=mon/1.0; R=[]
K={c:C for c,C in dict(none=.84,B4C=.83,**{'3He':.97}).items()}
SP={c:{p:split(p,c) for p in PERS} for c in(1.,2.)}
from scipy.optimize import minimize_scalar
for nm,cut,i0,sy,sh in(('as slow',1.,0,0,0),('+3 %',1.,0,.03,0),('+3 %, beam shape',1.,0,.03,1),('+3 %, from 3.6',1.,3,.03,0),('+3 %, beam, from 3.6',1.,3,.03,1),('same, cut 2',2.,3,.03,1)):
    for k in('soft','step','hard'):
        for p in PERS:
            d,v,e,ve=D(p,k); O=SP[cut][p][k].sum(2); g=(mon if sh else np.ones(9))*K[p]; A=O[0]*g; vA=O[1]*g*g; q=slice(i0,None); V=v+ve+(sy*d)**2; a,C,c=lsq((d-e)[q],V[q],A[:,q],vA[:,q])
            f=[]
            y=(d-e)[q]; B=A[:,q]
            def c1(P): return ((y-P*B[0]-B[1]*1.)**2/(V[q]+P*P*vA[0,q]+vA[1,q])).sum()
            def c2(P): return ((y-P*(B[0]+B[1]))**2/(V[q]+P*P*vA[:,q].sum(0))).sum()
            u=minimize_scalar(c2,bounds=(.3,6),method='bounded'); R.append(dict(form=nm,win=k,per=p,P=a[0],eP=C[0,0]**.5,W=a[1],eW=C[1,1]**.5,chi2=c,WoverP=a[1]/a[0],one=u.x,chi2_one=u.fun,ndf=len(y)-2))
R=pd.DataFrame(R); R.to_csv('pw.csv',index=False); print(R.round(2).to_string())
