"""t1b.py -- numbers around the test: probabilities, 1-3 ms count, and what in the physics could move the share of kinks 15.5-50.9 deg within 20 mm of the axis: share against electron energy at birth and birth class (Geant4), and the measured plastic amplitudes early / late"""
import sys,os; HERE=os.getcwd(); P2='/media/ucla/work/ntof_pass2/holistic4/pairs2'; sys.path.insert(0,P2); os.chdir(P2)
import simlib,lib; from tailtest import *; from scipy.stats import poisson,binomtest,ks_2samp
g=np.random.default_rng(3); pois=lambda mu,e: g.poisson(np.clip(g.normal(mu,e,400000),0.01,None)); O=[]
for nm,n,mu,e in (('test sample',20,22.3,1.9),('standard cuts 8-26',7,22.1,1.8),('both',27,44.4,3.6),('late, three samples',39,37.3,2.6)): y=pois(mu,e); O.append(dict(what=nm,seen=n,exp=mu,err=e,p_low=(y<=n).mean(),p_high=(y>=n).mean()))
O.append(dict(what='test sample if lack .32 is real',seen=20,exp=7.1,err=.6,p_low=(pois(7.1,.6)<=20).mean(),p_high=(pois(7.1,.6)>=20).mean())); print(pd.DataFrame(O).round(5).to_string()); print('two early samples against each other',binomtest(7,27,22.1/44.4).pvalue)
J=crossing(); J=J[((J.arm1==2)&(J.arm2==3))|((J.arm1==3)&(J.arm2==2))].reset_index(drop=True); m=simlib.smear(J,'cos',.043); k=m.k.to_numpy(); T=J['T1'].to_numpy()[k]; c=J.cls.to_numpy()[k]; w=J.wt.to_numpy()[k]*m.w.to_numpy(); s=(m.sig&(m.open>129.1)).to_numpy(); t=s&(m.open<164.5).to_numpy(); sb=(m.sb&(m.open>150)).to_numpy(); L=[]
for nm,q in [('all',T>0)]+[(f'birth energy {a}-{b} MeV',(T>=a)&(T<b)) for a,b in ((3.5,5),(5,6.5),(6.5,8),(8,10),(10,13.4))]+[('born in '+x,c==x) for x in ('pl','wa','li','ls')]:
    S=w[s&q].sum(); p=w[t&q].sum()/S; n=len(np.unique(k[s&q])); L.append(dict(sel=nm,share_region=p,e=np.sqrt(p*(1-p)/max(n,1)),events=n,region_per_sideband=w[t&q].sum()/w[sb&q].sum()))
print(pd.DataFrame(L).round(3).to_string()); os.chdir(HERE); pd.DataFrame(L).to_csv('phys_share.csv',index=False)
q=pd.read_parquet('ac_q.parquet'); q=q[q.kink<50.9]
for nm,z in (('20-200',q[q.vax.between(20,200)&(q.kink>5)]),('0-20',q[q.vax<20]),('0-20 region',q[(q.vax<20)&(q.kink>15.5)])):
    e,l=z[z.w<2],z[z.w==2]; print(nm,'plastic of the second arm [mV] quartiles early',np.percentile(e.pmv2,[25,50,75]).round(0),'late',np.percentile(l.pmv2,[25,50,75]).round(0),'KS p %.3f'%ks_2samp(e.pmv2,l.pmv2).pvalue)
d=pd.read_parquet('early/cache/pairs_beam.parquet'); os.chdir('early'); lib.TW=[(1,3),(3,5),(5,8)]; d=lib.load(); d=d[(d.pair=='AC')&d.inn&d.sig&(d.open>129.1)].drop_duplicates(['run','sub','pid']); print('1-8 ms, <20 mm: region/above by slice',[(int(((d.w==i)&(d.open<=164.5)).sum()),int(((d.w==i)&(d.open>164.5)).sum())) for i in range(3)])
