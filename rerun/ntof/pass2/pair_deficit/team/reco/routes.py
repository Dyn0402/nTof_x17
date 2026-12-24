"""routes.py -- the two prediction routes on the same denominator, decomposed."""
import os,sys; sys.path.insert(0,'/home/dylan/PycharmProjects/nTof_x17'); os.environ.setdefault('WORK_DATA','/media/ucla/work')
import numpy as np,pandas as pd
G='/media/ucla/work/ntof_pass2/g4_sim/same_arm/out/'
P=pd.read_parquet(G+'g4_pairs.parquet'); S=pd.read_parquet(G+'g4_singles.parquet')
from sept26_prelim_analysis import same_chamber_physics as SP
import glob
for a,e1,e2,f2 in (('A',.8876,.5018,.47),('C',.8487,.4354,.39)):
    p=P[(P.arm==a)&P.trig]; s=S[(S.arm==a)&S.trig]; n=int(s.acc.sum()); ne=s[(s.tu.abs()<.5)&(s.tv.abs()<.5)].groupby(['file','event']).ngroups
    ok=(p[['tu1','tv1','tu2','tv2']].abs()<.5).all(axis=1); out=ok&(p.dw1>0)&(p.dw2>0)
    try:
        sep=SP._sep_eff(a); at=lambda c,t,k:p[f'{c}0{k}']+p[f'{t}{k}']*(20-p[f'w0{k}'])
        w=np.nan_to_num(sep(at('u','tu',1)-at('u','tu',2),at('v','tv',1)-at('v','tv',2)))
        E=pd.read_csv(SP.src_dir(SP.CHAIN)/f'{SP.CHAIN}_{a}'/'two_track_efficiency_axis.csv'); print(SP.src_dir(SP.CHAIN)); print(E.to_string()[:1800])
    except Exception as e: print('sep',e); w=np.ones(len(p))
    print(a,'singles acc (smeared)',n,'events with single',ne,'pairs true acc',ok.sum(),'outward',out.sum(),'sum p_acc',round(p.p_acc.sum(),1),'mean sep eff',round(w[out].mean(),3),'smearing loss',round(p.p_acc.sum()/w[out].sum(),3))
    print('   route 1 (digi): r2*eps2/eps1 =',round(ok.sum()/ne*e2/e1,4),'  route 2 without F_TWO: ratio*eps1 =',round(p.p_acc.sum()/n*e1,4),' with F_TWO',round(p.p_acc.sum()/n*e1*f2,4),' eps2/eps1^2 =',round(e2/e1**2,3),' vs sep eff',round(w[out].mean(),3),' sep*F_TWO',round(w[out].mean()*f2,3))
