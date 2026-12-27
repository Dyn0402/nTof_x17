"""absol.py -- absolute test: SILI counts per 7e12 recorded protons against evaluated EAR2 flux x 6Li(n,t). -> absol.csv"""
import numpy as np,uproot,pandas as pd
x=np.loadtxt('flux/3-Li-6_na.xs',comments=['#','//']); X=x[:,0]; S=x[:,1]; print('sigma 0.0253 eV',np.interp(.0253,X,S), X[:3])
sc=1. if abs(np.interp(.0253,X,S)-940)<50 else 1e6; s=lambda E:np.interp(E,X/(1 if sc==1 else 1e-6),S)
v,e=uproot.open('/home/dylan/PycharmProjects/nTof_x17/ear2_beam/data/Final_evaluated_flux_Phase4_EAR2.root')['h_flux_ear2'].to_numpy(); c=np.sqrt(e[1:]*e[:-1]); dl=np.log(e[1:]/e[:-1])
vs,es=uproot.open('flux/SiMon2_flux.root')['hFlux_HI'].to_numpy(); 
D=pd.read_csv('per_run.csv'); D=D[(D.run>=224269)&(D.run<=224718)&(D.nomP>100)]
nA=78.8e-6*.602214/ np.array([6.0151,25.0135]); print('n6 at/b if mass is 6Li, 6LiF',nA)
rows=[]
for w,(a,b) in dict(th=(.0105,.1),ep=(.1,1.),ev=(1.,100.),kev=(100.,1e4)).items():
    m=(c>a)&(c<b); R=(v*dl*s(c))[m].sum()*1e-0; Rs=(vs*dl*s(c))[m].sum(); C=D[w].median()
    rows.append(dict(w=w,flux=(v*dl)[m].sum(),counts=C,rms=D[w].std()/C,n_eps_eval=C/R,n_eps_simon=C/Rs,ratio_LiF_eval=C/(R*nA[1]*.092),ratio_LiF_simon=C/(Rs*nA[1]*.092)))
T=pd.DataFrame(rows); T.to_csv('absol.csv',index=False); print(T.to_string())
