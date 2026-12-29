"""dump.py -- run with iron in place of the borated polyethylene of the beam dump (no target, beam < 2 eV): captures and hard pulses born in the dump -> dump.csv"""
import numpy as np,pandas as pd,uproot,sys,glob,os; sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic3/room'); from ana import npulse
W=pd.read_csv('../../holistic3/xs/cap/reweight_capture.csv').pivot(index='Z',columns='Edep_lo',values='weight').ffill(axis=1).clip(.1,8).fillna(1.); LU=np.ones((120,24))
for z in W.index: LU[z]=W.loc[z].to_numpy()
F=[t for t in('dFe_a','dFe_b') if os.path.getsize(f'sim/{t}_clu.root')>1000]; w=npulse(.001,2.)/(1e6*len(F)); D=[];C=[]
for t in F:
    T=pd.read_csv(f'sim/{t}_tally.csv'); C.append(T); V=T.drop_duplicates('vol').set_index('vol')[['name','tag']]
    a=uproot.open(f'sim/{t}_clu.root')['clu'].arrays(['p','g','arm','t','kind','Z','vol','E0'],library='np')
    for b in(0,1):
        m=(a['p'][:,b]>.4)&(a['t']>1.0079e6)&(a['t']<19.95e6)&(a['kind']!=3); D.append(pd.DataFrame(dict(run=t,e=a['p'][m,b],arm=a['arm'][m],ms=a['t'][m]/1e6,Z=a['Z'][m],kind=a['kind'][m],tag=V.tag.reindex(a['vol'][m]).to_numpy(),name=V.name.reindex(a['vol'][m]).to_numpy())))
D=pd.concat(D); D['w']=w*np.where(D.kind==1,LU[D.Z,np.minimum((D.e*2).astype(int),23)],1.); C=pd.concat(C); C=C[C.tb.between(25,35)]; C['n']*=np.where(C.tb==35,.45,1)*w
print('weight',w,'runs',F); print('captures',C[C.kind.isin([1,2])&(C.tag=='dump')].groupby(['name','kind','Z']).n.sum().round(0).to_string())
h=(D.e>3)&(D.e<7); so=(D.e>1)&(D.e<1.75); G=D.assign(h=h*D.w,v=(h*D.w)**2,n=h*1,s=so*D.w).groupby('tag')[['h','v','n','s']].sum(); G['e']=G.v**.5; G.drop(columns='v').to_csv('dump.csv'); print(G.round(2).to_string()); print('total hard',(h*D.w).sum()); q=D[h&(D.tag=='dump')]; print(q.to_string())
