"""edgefit.py -- does the time shape prefer the edge source with lead or without? data = P prompt + W wandered + H edge, H fixed 1 or free (P, W >= 0); W may be fixed to 1 -> edgefit.csv"""
from wfit import *
from scipy.optimize import nnls
R=[]
for p in PERS:
    O=split(p,1.)
    for k in('soft','step','hard'):
        u,v_=WN[k][2:]; d,v,_,_=D(p,k)
        for es in(('E_3He' if p=='3He' else 'E_none'),'E_nopb'):
            e,ve=(Z[es][i][:,:,u:v_].sum((0,2)) for i in(0,1)); A,B=O[k][0].sum(1); vA,vB=O[k][1].sum(1)
            for nm in('H=1','H free','H free, W=1'):
                a=np.array([1.5,.5,1.])
                for _ in range(5):
                    s=np.sqrt(v+a[0]**2*vA+a[1]**2*vB+a[2]**2*ve)
                    if nm=='H=1': x,r=nnls((np.array([A,B])/s).T,(d-e)/s); a=np.r_[x,1]
                    elif nm=='H free': x,r=nnls((np.array([A,B,e])/s).T,d/s); a=x
                    else: x,r=nnls((np.array([A,e])/s).T,(d-B)/s); a=np.array([x[0],1,x[1]])
                R.append(dict(per=p,win=k,edge='no lead' if es=='E_nopb' else 'lead',fit=nm,P=a[0],W=a[1],H=a[2],chi2=r*r))
R=pd.DataFrame(R); R.to_csv('edgefit.csv',index=False); print(R.round(2).to_string())
