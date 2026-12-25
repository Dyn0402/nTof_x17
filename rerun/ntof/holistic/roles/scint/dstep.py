"""Wall D step in runs 135-143 and split-half confirmation of all edges. (1) D wall groups per run; (2) all wall groups pooled in edge units, 135-143 against neighbours; (3) edges from odd and even bunches. -> dstep.csv, edges_half.csv"""
import warnings; warnings.filterwarnings('ignore')
from teq import *
C=pd.read_parquet('live_cand.parquet'); L=C[C.t>12]; R=[]
E=pd.read_csv('edges.csv').set_index(['arm','kind','ch']).T_eq
d,_=sel(L,3,'wall',4)
print('D4 per run'); [print(r,{k:(round(v,2) if v==v else v) for k,v in teq(q,40,40).items() if k in('T_eq','T_err','P','near')}) for r,q in d.groupby('run') if r>=110]
ep=lambda r:np.select([r.between(135,143),r.between(110,132),r>=145],['135-143','110-132','145-162'],'before')
for a in range(4):
    Q=[]
    for g in(1,2,3,4):
        if a==3 and g==4: continue
        d,_=sel(L,a,'wall',g); d=d.copy(); d['x']=d.x/E['ABCD'[a],'wall',g]; Q.append(d)
    Q=pd.concat(Q)
    for e,q in Q.groupby(ep(Q.run)): t=teq(q,1.,100); R.append(dict(arm='ABCD'[a],groups='1-3' if a==3 else '1-4',epoch=e,ratio=t.get('T_eq'),err=t.get('T_err'),P=t.get('P'),near=t['near']))
d,_=sel(L,3,'wall',4); d=d.copy(); d['x']/=E['D','wall',4]
for e,q in d.groupby(ep(d.run)): t=teq(q,1.,100); R.append(dict(arm='D',groups='4',epoch=e,ratio=t.get('T_eq'),err=t.get('T_err'),P=t.get('P'),near=t['near']))
R=pd.DataFrame(R); R.to_csv('dstep.csv',index=False); print(R.round(3).to_string())
H=table(L[~L.run.between(134,144)],lambda d:np.where(d.bunch%2,'odd','even'),'edges_half.csv',100); p=H.pivot(index=['kind','arm','ch'],columns='slice',values=['T_eq','T_err']); z=(p.T_eq.odd-p.T_eq.even)/np.hypot(p.T_err.odd,p.T_err.even); p['pull']=z; print(p.round(2).to_string(),'\nchi2',(z**2).sum().round(1),'/',len(z))
