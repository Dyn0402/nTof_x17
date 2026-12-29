"""mk_checks.py -- plastic_checks.csv for the repository: measured pulse heights of known energies per period and bar, for the test. Columns: light L [MeV], measured mV, its own error (relative), what. -> patch/b/.../plastic_checks.csv"""
import resp as RP,pandas as pd,numpy as np; from resp import BARS; import step2 as S2; from ll import smear; import ll,glob; O=[]
s=pd.read_csv('step2.csv'); s=s[(s.eg<.03)&(s.chi<3)&s.g.between(.87,1.15)]
for (p,b),g in s.groupby(['period','bar']):
    w=1/(g.eg**2+.01**2); m=np.exp((w*np.log(g.step_mV)).sum()/w.sum()); O.append(dict(period=p,bar=b,what='H 2.223 MeV line',L=1.95,mV=m,err=np.hypot(w.sum()**-.5,.01),runs=' '.join(map(str,g.run))))
# 478 keV line of 10B in the B4C runs, shape at .2-.45 MeV
x=ll.light(ll.bars(ll.sim('b_cap')[0],emin=.05)); rng=np.random.default_rng(2); x=rng.choice(np.maximum(x,1e-3),150000); 
S2.hy=x; S2.Z=rng.normal(size=len(x)); z=[np.load(f'/media/ucla/work/ntof_pass2/holistic3/ref3/room2/r_{r}.npz') for r in(224450,224452)]
for b in BARS:
    i,j=np.searchsorted(z[0]['TE'],[1.99,11.01]); y=sum(q['H_'+b][i:j].sum(0).astype(float) for q in z); lo=max(.19,float(RP.light(6.5,b,'pre')))
    g,e,c,_=S2.fit(z[0]['AE'],y,b,'pre',lo,.48); print('478',b,'from',round(lo,2),'g',round(g,3),'+-',round(e,3),'chi2',round(c,1)); 
    if .87<g<1.15 and c<5 and e<.05: O.append(dict(period='pre',bar=b,what='10B 478 keV line',L=.31,mV=float(RP.mV(.31,b,'pre',dk=g)),err=np.hypot(e,.03),runs='224450 224452'))
K=pd.read_csv('kprod.csv').set_index('bar'); T=pd.read_csv('trk12b.csv').query('half==2').set_index('bar')
for b in BARS: O.append(dict(period='prod',bar=b,what='12B electrons, tracks',L=4.,mV=float(RP.mV(4.,b,'prod',dk=T.k_trk[b]*K.k[b]/RP.G.k_prod[b])),err=.01,runs='DREAM 100-156'))
M=pd.read_csv('muon_final.csv'); M=M[(M.which=='tube')&(M.ws==1)]
for b in BARS:
    for q in(20,60,88): r=M[(M.bar==b)&(M.q==q)].iloc[0]; O.append(dict(period='beamoff',bar=b,what=f'cosmic muons, quantile {q} %',L=r.E,mV=float(RP.mV(r.E,b,'beamoff'))*r.ratio,err=np.hypot(r.err,.01),runs='224678-684'))
O=pd.DataFrame(O); O['L_table']=[float(RP.light(m,b,p)) for m,b,p in zip(O.mV,O.bar,O.period)]; O['r']=O.L_table/O.L; pd.set_option('display.width',200); print(O.pivot_table(index=['what','period'],columns='bar',values='r').round(3).to_string())
O.drop(columns=['L_table','r']).round(4).to_csv('patch/b/ntof_calorimetry/scint_cal_tables/plastic_checks.csv',index=False)
