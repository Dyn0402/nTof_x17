"""size.py <strata.json> -- decays needed for a 3 % statistical error on the second-track fraction per chamber, at the three beam places, when a share f of the decays is generated with the beam at (6,0) and the rest at (10,4.5) (same capsule).
Found second tracks per decay = strata of the --pixe k sample x P(>= 2 tracks) of the last digitisation (pair .30/.27, near .037/.031; X-ray points 0.085, close/FINDINGS K7).  Effective statistics: weight P_target / ((1-f) P_10,4.5 + f P_6,0), with the own side of the wrap accepted twice as often (yield)."""
import sys,json,numpy as np,pandas as pd,beamweight as B
st=json.load(open(sys.argv[1])); PR=dict(A=dict(pair=.3005,xray=.085,near=.0367),C=dict(pair=.2737,xray=.085,near=.0313)); M={a:sum(st[a][k]*PR[a][k] for k in PR[a])/st['decays'] for a in 'AC'}; print('found second tracks per 1e6 decays',{a:round(1e6*m,1) for a,m in M.items()})
L=[pd.read_csv(p) for p in('b12_cfrp_ear2_pose1226.csv','b12_cfrp_ear2_pose1226_b60.csv')]; PL=[(10.,4.5),(6.,0.),(12.,6.)]; D=lambda d,p:B.P(d.x_mm-B.CAP[0]-p[0],d.z_mm-B.CAP[1]-p[1]); R=[]
for f in(0,.1,.2,.3,.4,.5):
    d=pd.concat([L[0].iloc[:int(200000*(1-f))],L[1].iloc[:int(200000*f)]]); q=(1-f)*D(d,PL[0])+f*D(d,PL[1])
    for a,sg in(('A',1),('C',-1)):
        acc=np.where(sg*(d.z_mm-B.CAP[1])>0,2.,1.)          # chance to be kept, not a weight
        for p in PL: w=D(d,p)/q; ess=(acc*w).sum()**2/(acc*w*w).sum()/acc.sum(); R.append(dict(f=f,arm=a,place=str(p),ess=ess,need_1e6=1/(M[a]*1e6*ess*.03**2)))
R=pd.DataFrame(R); print(R.pivot(index='f',columns=['arm','place'],values='ess').round(2).to_string()); print('decays [1e6] for 3 %'); print(R.pivot(index='f',columns=['arm','place'],values='need_1e6').round(0).to_string())
