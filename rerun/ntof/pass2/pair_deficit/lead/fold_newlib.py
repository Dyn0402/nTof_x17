"""fold_newlib.py -- predicted same-chamber pair fraction of neutron captures with the library g3163d6b (measured Al gammas, 2 mm plates), against the capture part of the data.
True pair fraction at the measured trigger edges (bar sums, wall 0.285 MeV, plastic 3.2 MeV) x two-track efficiency folded over the true separation (response of both digitised libraries together),
x 'same cuts on both sides' and 'real / digitised' from the team (reco).  -> results/capture_prediction.csv"""
import glob,json,os,sys
from pathlib import Path
import numpy as np,pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[5])); from sept26_prelim_analysis import same_chamber_g4 as G
W=Path('/media/ucla/work/ntof_pass2'); R=W/'g4_sim/pair_response'; O=Path(__file__).resolve().parents[1]/'results'; E=np.array([0,24,40,80,400.]); WM=35.1
CUT={'A':(.84,.09),'C':(.90,.09)}; REAL={'A':(.96,.07),'C':(.84,.06)}; DATA={'A':(1.5,.25),'C':(1.18,.18)}
L,C=G.load(W/'g4lib2/parts_lib'); L=L[(L.w_max-L.w_min)>=20]; rows=[]
Q=[]
for arm in range(4):                                   # the four chambers together: same source, same local geometry (gaps differ by a few mm)
    Ro,t,_=G.frame(L,arm); q=L[L.arm==arm].copy(); d=np.c_[q.px0,q.py0,q.pz0]@Ro.T; q['tu'],q['tv']=d[:,0]/d[:,2],d[:,1]/d[:,2]; q=q[(q.tu.abs()<.5)&(q.tv.abs()<.5)]
    q['um'],q['vm']=q.u0+q.tu*(WM-q.w0),q.v0+q.tv*(WM-q.w0); Q.append(q)
Q=pd.concat(Q)
def true(m):
    g=Q[m].groupby(['file','event','arm']); s=g.size(); P=s[s>=2]; x=g.agg(u0=('um','min'),u1=('um','max'),v0=('vm','min'),v1=('vm','max')).loc[P.index]; h=np.histogram(np.maximum(x.u1-x.u0,x.v1-x.v0),E)[0]
    by=[100*(s.xs(k,level='arm')>=2).mean() for k in range(4)]; return len(s),len(P),h/h.sum(),by
wb,pb=Q.wall_bar_eV,Q.plas_bar_eV
SEL=[('0.5 / 0.5 MIP',(wb>=.5*.4751e6)&(pb>=.5*3.3494e6)),('wall 0.285, plastic 2.4 MeV',(wb>=.285e6)&(pb>=2.4e6)),('measured edges x0.85',(wb>=.85*.285e6)&(pb>=.85*3.2e6)),('measured edges',(wb>=.285e6)&(pb>=3.2e6)),('measured edges x1.15',(wb>=1.15*.285e6)&(pb>=1.15*3.2e6))]
for lab,m in SEL:
    N,nP,f,by=true(m); r=nP/N; print(f'{lab}: tracked {N}, pairs {nP}, r2 {100*r:.2f} +- {100*nP**.5/N:.2f} %, D B A C',np.round(by,2),'separation shares',f.round(2))
    for a in 'AC':
        X=('he055e49','g3163d6b'); j=[json.load(open(R/f'g4_{a}_ear2_{x}_pass2_response.json')) for x in X]; Z=pd.concat([pd.read_parquet(R/f'g4_{a}_ear2_{x}_pass2_pairs.parquet') for x in X]); Z=Z[Z.kind.str.startswith('true')]
        n=np.histogram(Z.dmax,E)[0]; k=np.histogram(Z.dmax[Z.found_both.astype(bool)],E)[0]; eff=k/n; w=[x['n_lep1'] for x in j]; p1=np.average([x['p_ge1_given_1'] for x in j],weights=w); f12=np.average([x['p_ge2_given_1_lt40'] for x in j],weights=w)
        e2=(f*eff).sum(); de=np.sqrt((f**2*eff*(1-eff)/n).sum()); c,dc=CUT[a]; z,dz=REAL[a]; pr=100*(r*e2+(1-r)*f12)/p1*c*z; dp=pr*np.sqrt(1/nP+(de/e2)**2+(dc/c)**2+(dz/z)**2); D,dD=DATA[a]
        rows.append(dict(arm=a,trigger=lab,tracked=N,pairs=nP,r2_true=100*r,r2_err=100*nP**.5/N,eff2=e2,prediction=pr,prediction_err=dp,data=D,data_err=dD,ratio=D/pr,ratio_err=D/pr*np.hypot(dD/D,dp/pr)))
T=pd.DataFrame(rows); T.to_csv(O/'capture_prediction.csv',index=False); print(T.drop(columns=['tracked','pairs','r2_true','r2_err']).round(2).to_string())
