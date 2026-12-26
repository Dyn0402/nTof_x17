"""budget.py -- predicted and measured 12B in the capsule wrap with every error, part 2: scint_cal, right vertex list, pose from tracks + arm rates, wrap mass treated in both. -> budget.csv, budget.json"""
import numpy as np,pandas as pd,json
r=np.random.default_rng(1); n=400000; g=lambda s:np.exp(r.normal(0,s,n)); u=lambda a,b:r.uniform(a,b,n)
# pose: column relative to the pose (6,0) = 0.85 at (10,4.5); 0.97 at the tracks' own minimum, 0.73 at (12,6)
pose=np.clip(r.normal(.85,.07,n),.6,1.05); wrap=g(.11)
P=[('cross-section integral (n_TOF EAR1 activation)',g(.07)),('cross-section shape',g(.04)),('EAR2 flux 14-100 MeV',g(.063)),('capsule pose and beam offset (0.85+-0.07 of the pose (6,0))',pose/.85),('beam width above 1 MeV',g(.04)),('flight path / height',u(.88,1.)/.94),('attenuation in the capsule',g(.03)),('CFRP density and carbon fraction',g(.05)),('CFRP thickness 0.9+-0.1 mm (assumed error)',wrap)]
tot=np.prod([x for _,x in P],0); pr=627*.85*tot
M=[('plastic and wall energy scale (2-6 % per bar, partly common)',g(.05)),('cut energy: 987 at the edges, 1045 at 3.3, 1080 at 4-6 MeV',g(.04)),('pose in the acceptance (1020-1045)',g(.02)),('arms do not agree fully (10 % rms at (10,3), 4 arms)',g(.05)),('share outside the capsule 0.154+-0.03',g(.035)),('Geant4 electron transport, 12B spectrum (assumed)',g(.03)),('statistics, cosmics, proton number',g(.015)),('wrap thickness in the absorption (0.15 per unit)',1+.15*(wrap-1))]
m=1030*np.prod([x for _,x in M],0); ra=m/pr; q=lambda x:[float(np.median(x)),float((np.percentile(x,84)-np.percentile(x,16))/2)]; sb=15.6*ra
for f in(1.,.85,.73): k=627*f; print('column',f,'pred',round(k),'ratio',round(1030/k,2),'wrap mass factor needed',round((1030*.85)/(k-1030*.15),2))
D=dict(pred_atoms=q(pr),meas_capsule=q(m),meas_all=q(m/(1-.154)),ratio=q(ra),ratio95=[float(v) for v in np.percentile(ra,[2.5,97.5])],p_ratio_below_1=float((ra<1).mean()),implied_sigma_14_100_mb=q(sb),implied_sigma_over_E_mb=q(37*ra),pred_triggers_capsule=q(101.4*.846*pr/m))
T=[('PREDICTION',np.nan)]+[(k,100*np.std(np.log(x))) for k,x in P]+[('total prediction',100*np.std(np.log(pr))),('MEASUREMENT',np.nan)]+[(k,100*np.std(np.log(x))) for k,x in M]+[('total measurement',100*np.std(np.log(m)))]
T=pd.DataFrame(T,columns=['source','percent']); T.to_csv('budget.csv',index=False); json.dump(D,open('budget.json','w'),indent=1); print(T.round(1).to_string()); print(json.dumps(D,indent=1))
