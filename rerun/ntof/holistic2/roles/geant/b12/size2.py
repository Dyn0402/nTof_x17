"""size2.py <dir of select_b12.py on the test jobs> -- statistical error of the second-track fraction expected from b12prod (24e6 at (10,4.5) + 8e6 at (6,0) + 6e6 test) and b12heavy (8e6).
Found second tracks per decay with csecond's acceptance (board 02:45): e x pairs + o x tracked, A e .297 o 53e-5, C e .282 o 47e-5.  Statistics left after the weights for mixed points: size.py's formula at f = 8/38, here with the birth points of the tracked events themselves."""
import sys,json,numpy as np,pandas as pd,beamweight as B
W=sys.argv[1]+'/'; T=pd.read_parquet(W+'truth.parquet'); N=json.load(open(W+'strata.json'))['decays']; L=pd.read_csv('b12_cfrp_ear2_pose1226_b60.csv'); D=lambda x,z,p:B.P(x-B.CAP[0]-p[0],z-B.CAP[1]-p[1]); f=8/38; R=[]
for a,g,e,o in(('A',2,.297,53e-5),('C',3,.282,47e-5)):
    t=T[T.arm==g]; M=(e*(t.kind=='pair').sum()+o*len(t))/N; ps=100*(t.kind=='pair').mean(); q=(1-f)*D(t.x,t.z,B.GEN)+f*D(t.x,t.z,(6.,0.)); g0=D(t.x,t.z,B.GEN)
    for p in((10.,4.5),(6.,0.),(12.,6.)):
        # events come from density g0; importance weight to the mixture q, then target weight P/q:  sum w = E_q[P/q], sum w2 = E_q[(P/q)^2]
        m=g0>0; r=(q/np.where(m,g0,1))[m]; w=(D(t.x,t.z,p)/np.where(q>0,q,1))[m]; c=r<20; ess=(r*w)[c].sum()**2/(r*w*w)[c].sum()/r[c].sum(); n=M*38e6*ess; R.append(dict(chamber=a,place=str(p),true_pair_pct=ps,found_per_1e6=M*1e6,stat_left=ess,found_eff=n,rel_err_pct=100/n**.5))
    R.append(dict(chamber=a,place='heavy (10.0, 4.5)',true_pair_pct=ps,found_per_1e6=M*1e6,stat_left=1.,found_eff=M*8e6,rel_err_pct=100/(M*8e6)**.5))
R=pd.DataFrame(R); print(R.round(3).to_string(index=False)); R.to_csv('size2.csv',index=False); h=R[R.place.str.startswith('heavy')].found_eff.sum(); print('heavy, A and C together: %.1f %%; 1.0 against 1.3 = %.1f sigma (statistics of the simulation only)'%(100/h**.5,.3/1.3*h**.5))
