"""split.py -- (b) rate of late second tracks per 1e5 tracked events (f<0.85, |dt|<600 ns, randoms and cosmics NOT subtracted), split by properties of the event and of the stronger track; chi2 for a flat rate. A and C. -> split.csv"""
import numpy as np,pandas as pd; O='/media/ucla/work/ntof_pass2/holistic2/csecond/'; H='/media/ucla/work/ntof_pass2/holistic/'
B=pd.read_parquet(H+'close/pairb_beam.parquet',columns=['tag','arm','event_id','fm','dt','s']); B['tag']=B.tag.astype(str)
def load(a):
    e=pd.read_parquet(O+f'ev_{a}.parquet'); e['tag']=e.tag.astype(str); e=e.merge(B[B.arm==a].drop(columns='arm'),on=['tag','event_id'],how='left'); e['two']=(e.n==2)&(e.fm<.85); e['tm']=np.maximum(abs(e.tanx),abs(e.tany)); e['rno']=e.run.astype(str).str[4:].astype(int); return e
if __name__=='__main__':
    R=[]
    E={a:load(a) for a in 'AC'}
    V=dict(ms=[25,30,36,44,55,76],q_total=8,tm=[0,.06,.12,.2,.3,.5],dca_source_mm=[0,5,10,20,40,60,1000],x_local=np.arange(-200,201,50),y_local=np.arange(-200,201,50),chi2dof_x=6,chi2dof_y=6,wmv=6,pmv=6,wg=None,pb=None,x_ftst=None,rno=[84,103,117,129,146,155,163],wboth=None)
    for v,b in V.items():
        for a in 'AC':
            e=E[a]; x=e[v]; k=x if b is None else pd.qcut(x,b,duplicates='drop') if isinstance(b,int) else pd.cut(x,b,include_lowest=True); g=e.groupby(k,observed=True).two.agg(['sum','size']); g=g[g['size']>3000]; m=g['sum'].sum()/g['size'].sum(); c=((g['sum']-m*g['size'])**2/(m*g['size'])).sum(); print(f'{v} {a} chi2 {c:.1f}/{len(g)-1}  '+'  '.join(f"{(f'{i.right:.3g}' if hasattr(i,'right') else i)}:{s/n*1e5:.0f}±{s**.5/n*1e5:.0f}" for i,s,n in zip(g.index,g['sum'],g['size'])))
            R+=[dict(arm=a,var=v,bin=str(i),n=n,two=s,rate=s/n*1e5,err=s**.5/n*1e5,chi2=c,ndf=len(g)-1) for i,s,n in zip(g.index,g['sum'],g['size'])]
    pd.DataFrame(R).to_csv(O+'split.csv',index=False)
