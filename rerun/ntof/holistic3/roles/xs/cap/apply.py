"""apply.py -- the reweighting on room's stored clusters (w20, b4h, jn): soft, hard, spectrum by deposit, and share of plastic pulses above 3 MeV with a wall pulse, before and after; wall share by capturing element -> applied.csv"""
import sys,os,glob,numpy as np,pandas as pd,uproot; from collections import defaultdict; H='/media/ucla/work/ntof_pass2/holistic3/'; exec(open(H+'ref3/room2/sim.py').read().split("R='../../room/'")[0].split('"""',2)[2]); sys.path.insert(0,H+'../holistic2/escale'); import ll; from ll import smear; B=pd.read_csv(ll.H+'tables/plastic.csv').set_index('bar')
W=pd.read_csv('reweight_capture.csv').pivot(index='Z',columns='Edep_lo',values='weight').ffill(axis=1).clip(.1,8).fillna(1.); LU=np.ones((120,24)); 
for z in W.index: LU[z]=W.loc[z].to_numpy()
WTH=dict(A=29/85,B=37/122,C=40/120,D=40/125); rng=np.random.default_rng(4); ed=np.r_[1,1.75,3,4,5,6,7,8.]; O=[]
for s,d,sub in (('jn','july','july'),('b4h','var2','var2'),('w20','wrap','wrap')):
    J=[l.split() for l in open(f'{H}room/condor/{sub}.sub')]; J=[f for f in J if len(f)==8 and f[1].isdigit() and f[0].rsplit('_',2)[0]==s and os.path.exists(f'{H}room/eos/{d}/{f[0]}_clu.root')]; tot=defaultdict(int); D=[]
    for f in J: tot[f[3],f[4]]+=int(f[1])
    for f in J: a=uproot.open(f'{H}room/eos/{d}/{f[0]}_clu.root')['clu'].arrays(['p','g','arm','t','kind','Z'],library='np'); D.append(np.c_[a['p'],a['g'].max(1),a['arm'],a['t'],a['kind'],a['Z'],np.full(len(a['t']),N(float(f[3]),float(f[4]))/tot[f[3],f[4]])])
    D=np.concatenate(D); D=D[(D[:,4]>1.0079e6)&(D[:,4]<20.277e6)&(D[:,5]!=3)]; rw=lambda e:np.where(D[:,5]==1,LU[D[:,6].astype(int),np.minimum((e*2).astype(int),23)],1.); r=defaultdict(float); el=defaultdict(float); m2=D[:,:2].max(1)
    for arm,a in enumerate('DBAC'):
        k=D[:,3]==arm; E=np.zeros((k.sum(),2)); wl=D[k,2]>WTH[a]
        for b in(0,1): E[:,b]=smear(np.maximum(D[k,b],1e-3),rng.normal(size=k.sum()),B.a[f'{a}{b+1}'],B.b[f'{a}{b+1}']); w=D[k,7]; w2=w*rw(D[:,b])[k]; r['h0']=r['h0']+np.histogram(E[:,b],ed,weights=w)[0]; r['h1']=r['h1']+np.histogram(E[:,b],ed,weights=w2)[0]
        w2=w*rw(m2)[k]; M=E.max(1)
        for n,ww in(('0',w),('1',w2)):
            for t in(1.5,3): r[f'P{t}_{n}']+=ww[(M>t)&wl].sum(); r[f'S{t}_{n}']+=ww[M>t].sum()
        Z=D[k,6]
        for z in (1,6,13,14,26,29): q=(Z==z)&(M>3); el[z,'s']+=w[q].sum(); el[z,'p']+=w[q&wl].sum(); el[z,'v']+=(w[q&wl]**2).sum()
    print(s,'deposit bins',ed); print('  before',r['h0'].round(0)); print('  after ',r['h1'].round(0)); print('  factor',(r['h1']/r['h0']).round(3)); print('  P(wall|>3 MeV) before %.3f after %.3f; pairs > 1.5 MeV %.1f -> %.1f; pairs > 3 MeV %.1f -> %.1f'%(r['P3_0']/r['S3_0'],r['P3_1']/r['S3_1'],r['P1.5_0'],r['P1.5_1'],r['P3_0'],r['P3_1'])); print('  wall share by element >3 MeV',{z:(round(el[z,'p']/el[z,'s'],3),round(el[z,'v']**.5/el[z,'s'],3)) for z in (6,13,14,26,29) if el[z,'s']>0})
    O.append(dict(set=s,soft0=r['h0'][0],soft1=r['h1'][0],hard0=r['h0'][2:6].sum(),hard1=r['h1'][2:6].sum(),P0=r['P3_0']/r['S3_0'],P1=r['P3_1']/r['S3_1'],pairs15_0=r['P1.5_0'],pairs15_1=r['P1.5_1'],pairs3_0=r['P3_0'],pairs3_1=r['P3_1'],**{f'f_{a}-{b}':x for a,b,x in zip(ed[:-1],ed[1:],r['h1']/r['h0'])}))
pd.DataFrame(O).to_csv('applied.csv',index=False)
