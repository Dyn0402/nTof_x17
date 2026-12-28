"""d2t.py -- test D2: arrival-time difference of kept pairs = true pairs (shape of beam-off muon pairs) + flat part (randoms, or noise); fit of the flat part against the randoms measured in the silent arms -> d2t.csv"""
from lib2 import *; from scipy.optimize import minimize; O=pd.read_csv(S+'norm.csv').set_index(['arm','half']); D=pd.read_parquet(S+'pairs_beam.parquet'); D=D[D.kept]; M=pd.read_parquet(S+'pairs_off.parquet'); M=M[M.kept]; b=[0,30,60,90,120,180,240,300,400]; out=[]
F=pd.read_parquet(S+'trk_beam.parquet',columns=['arm','trig_this_arm','t_arr_ns','q_total']); F=F[F.trig_this_arm.fillna(False).astype(bool)]; RD=pd.read_parquet(S+'rand.parquet'); rng=np.random.default_rng(4)
for a in 'AC':
    t1=F[F.arm==a].t_arr_ns.dropna().sample(400000,replace=True,random_state=1).to_numpy(); fl=abs(rng.uniform(-240,480,400000)-t1); flat=np.histogram(fl,b)[0]/len(fl)
    for nm,m,mm in (('all',lambda p:p.sep>24,None),('faint',lambda p:(p.sep>24)&(p.q2<.7*{'A':3248,'C':3365}[a]),lambda p:(p.sep>24)&(p.q2<.7*{'A':4800,'C':4400}[a]))):
        mm=mm or m; d=D[D.arm==a]; d=d[m(d)]; o=M[M.arm==a]; o=o[mm(o)]; h=np.histogram(abs(d['dt']),b)[0]; s=np.histogram(abs(o['dt']),b)[0]+.5; s=s/s.sum(); f=flat/flat.sum(); nll=lambda x:-(h*np.log(np.clip(x[0]*f+(1-x[0])*s,1e-9,None))).sum(); g=np.linspace(-.2,.8,2001); y=np.array([nll([x]) for x in g]); i=y.argmin(); ok=g[y<y[i]+.5]; e=(ok[-1]-ok[0])/2; per=O.per1e5[a,'all']/len(D[D.arm==a])*h.sum(); r=RD[RD.arm==a]; fr=1. if nm=='all' else (r.q<.7*{'A':3248,'C':3365}[a]).mean(); ex={'A':.83,'C':.74}[a]*O.rand[a,'all']*fr; mu=g[i]*s*0+0; chi=((h-h.sum()*(g[i]*f+(1-g[i])*s))**2/np.maximum(h,1)).sum()
        # error of the muon template: 200 toys
        T=[]; 
        for _ in range(100): s2=rng.poisson(s*len(o))+.5; s2=s2/s2.sum(); yy=[-(h*np.log(np.clip(x*f+(1-x)*s2,1e-9,None))).sum() for x in g[::20]]; T.append(g[::20][int(np.argmin(yy))])
        e=np.hypot(e,np.std(T)); print(f'{a} {nm}: flat part {per*g[i]:.0f} +- {per*e:.0f} per 1e5, randoms expected {ex:.0f}; extra flat {per*g[i]-ex:.0f} +- {per*e:.0f}; chi2 {chi:.1f}/{len(h)-2}'); out.append(dict(arm=a,cls=nm,flat=per*g[i],err=per*e,rand=ex,chi2=chi))
pd.DataFrame(out).to_csv(S+'d2t.csv',index=False)
