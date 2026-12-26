"""oddtest.py -- the curve fitted on even runs, applied unchanged to the odd runs: for the 2.2 MeV singles and the late 12B spectrum the scale that the odd data ask for relative to the even curve, and chi2/ndf at scale 1. -> oddtest.csv"""
from joint import *; ur=np.unique(run); odd=ur[ur%2==1]; J=pd.read_csv(H+f'joint_{POSE}_even.csv').set_index('bar'); R=[]
for b in BARS:
    t,mu=setup(b,{}); d=data(b,odd); p=J.loc[b,['k','c','a','b','g_src']].to_numpy(float); r=dict(bar=b)
    for s in('h','b12'):
        S=np.linspace(.9,1.1,21); x=[]
        for f in S:
            q=p.copy(); q[0]*=f; T=model(q,t,{s:d[s]},{})[s]; e,y,v=d[s][:3]; c,_=nnls2(y,v,T); x.append(nnls2(y,v+sum(z*z*u for z,u in zip(c,T))/2,T)[1])
        x=np.array(x); i=int(np.clip(x.argmin(),3,17)); u=np.polyfit(S[i-3:i+4],x[i-3:i+4],2); n=len(y)-3; r[s+'_scale']=-u[1]/2/u[0]; r[s+'_err']=np.sqrt(max(x.min()/n,1)/u[0]) if u[0]>0 else np.nan; r[s+'_x1']=x[10]/n
    R.append(r)
R=pd.DataFrame(R); R.to_csv(H+'oddtest.csv',index=False); print(R.round(3).to_string())
