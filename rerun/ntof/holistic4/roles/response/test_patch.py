"""test_patch.py [root] -- old against new response. root = tree with ntof_calorimetry/ (default patch/t = copy with the patch applied; after the merge give the repo). Checks: old response identical to the unpatched file, new = resp.py, inverse, smearing, periods, errors. -> old_new.csv"""
import sys,os,subprocess,importlib.util as U,numpy as np,pandas as pd; H=os.path.dirname(os.path.abspath(__file__))+'/'; root=sys.argv[1] if len(sys.argv)>1 else H+'patch/t'
def ld(n,r): s=U.spec_from_file_location(n,r+'/ntof_calorimetry/scint_cal.py'); m=U.module_from_spec(s); s.loader.exec_module(m); return m
O,N=ld('o',H+'patch/a'),ld('n',root); E=np.r_[np.linspace(.3,12,60)]; B=list(O.P.index)
assert N.RESPONSE=='tube'; N.use('old')
for b in B:
    assert np.array_equal(O.plastic_mV(E,b),N.plastic_mV(E,b)) and np.array_equal(O.plastic_MeV(E*30,b),N.plastic_MeV(E*30,b)) and np.array_equal(O.smear_mV(E,b,np.random.default_rng(1)),N.smear_mV(E,b,np.random.default_rng(1))) and O.edge(b)==N.edge(b)
e=np.random.default_rng(2).uniform(0,8,(5000,2)); w=np.random.default_rng(3).uniform(0,1.5,(5000,4)); assert np.array_equal(O.triggers(e,w,'C',np.random.default_rng(4))[0],N.triggers(e,w,'C',np.random.default_rng(4))[0]); assert (O.ED.edge_MeV_e==N.ED.edge_MeV_e).all(); print('old response: identical to the present code')
N.use('tube'); os.chdir(H); sys.path.insert(0,H); import resp as RP; R=[]
for p,run in(('none',224345),('pre',224457),('eqfan',224503),('prod',224570)):
    for b in B:
        m=N.plastic_mV(E,b,run=run); assert np.allclose(m,RP.mV(E*N.LE,b,p),rtol=1e-4) and (np.diff(m)>0).all(); x,dx=N.plastic_MeV(m,b,run=run); assert np.allclose(x,E,rtol=2e-4) and (dx/x<.12).all(),(p,b,(dx/x).max())
        for e in(1,3,5,7): R.append(dict(period=p,bar=b,E=e,old_mV=float(O.plastic_mV(e,b)),new_mV=float(N.plastic_mV(e,b,run=run))))
for b in B: assert abs(N.plastic_MeV(N.edge(b),b)[0]-N.ED.edge_MeV_e[b])<.01; m=N.smear_mV(np.full(200000,3.),b,np.random.default_rng(5)); assert abs(m.mean()/N.plastic_mV(3.,b)-1)<.02,(b,m.mean()/N.plastic_mV(3.,b)); assert np.allclose(N.plastic_mV(E,b),N.plastic_mV(E,b,run=145))
for bad in(224466,224478,224489,224505,224400):
    try: N.plastic_mV(3.,'A1',run=bad); raise SystemExit(f'no error for run {bad}')
    except ValueError: pass
assert N.plastic_MeV(np.array([0.,-1.]),'A1')[0][0]==0
g=dict(os.environ,X17_SCINT_CAL='old'); assert subprocess.run([sys.executable,'-c','import scint_cal as s; assert s.RESPONSE=="old"'],cwd=root+'/ntof_calorimetry',env=g).returncode==0
R=pd.DataFrame(R); R['new/old']=R.new_mV/R.old_mV; R.to_csv('old_new.csv',index=False); print('new response: inverse, periods, errors, smearing ok'); print('production, new mV / old mV at the same energy'); print(R[R.period=='prod'].pivot(index='bar',columns='E',values='new/old').round(3).to_string())
print('energy read from a pulse of 7 MeV true (new law) with the old curve scaled to the gain at 1 MeV (as the early analyses did):'); q=R.pivot(index=['period','bar'],columns='E',values='new_mV')
D=[]
for (p,b),r in q.iterrows(): c=O.P.c[b]; k=O.P.k[b]; L=1*O.LE; f=lambda g:g*k*L/(1+c*g*L); from scipy.optimize import brentq; g=brentq(lambda g:f(g)-r[1],.02,5); m=r[7]; y=m/(g*k*(1-c*m/k)); D.append(dict(period=p,bar=b,E_old=y/O.LE))
print(pd.DataFrame(D).pivot(index='period',columns='bar',values='E_old').round(2).to_string())
