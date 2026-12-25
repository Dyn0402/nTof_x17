"""t65.py -- crossing-time test of the A-C events. T = t(wall A)-t(wall C)-14.25 ns (cal2.py). Classes by scintillators of the two arms."""
import numpy as np,pandas as pd; pd.set_option('display.width',250); pd.set_option('display.max_columns',40)
J=pd.read_parquet('sel_beam.parquet'); J=J[(J.pair=='AC')&(J.ms>=8)].copy(); J['T']=J.tw_A-J.tw_C-14.25; J['WA'],J['WC']=J.wmv_A>12,J.wmv_C>12; J['both']=J.WA&J.WC&J['T'].abs().lt(12); J['fA']=(J.wmv_A>.85*26)&(J.pmv_A>.85*112); J['fC']=(J.wmv_C>.85*38)&(J.pmv_C>.85*151)
J['cls']=np.select([J.sig&J.open.between(109,150),J.sig&J.open.between(150,160),J.sig&(J.open>160),J.sb],['sig109-150','sig150-160','sig160-180','sideband'],'other'); J['win']=pd.cut(J.ms,[8,12,25,76],labels=['8-12','12-25','25-76'])
B=[-12,-4.5,-3.5,-2.5,-1.5,-1,-.5,0,.5,1,1.5,2.5,3.5,4.5,12]
for c in('sig109-150','sig150-160','sig160-180','sideband'):
    q=J[J.cls==c]; r=[]
    for w,z in q.groupby('win',observed=False):
        b=z[z.both]; p=(b.pmv_A>60)&(b.pmv_C>60); r.append(dict(win=w,n=len(z),both_walls=len(b),only_A=(z.WA&~z.WC).sum(),only_C=(z.WC&~z.WA).sum(),fire_none=(~z.fA&~z.fC).sum(),neg=(b['T']<-1).sum(),mid=(b['T'].abs()<1).sum(),pos=(b['T']>1).sum(),both_plastics=p.sum()))
    print(c); print(pd.DataFrame(r).to_string(index=False)); b=q[q.both]; print('  T hist',dict(zip(B[:-1],np.histogram(b['T'],B)[0])))
J.to_parquet('ac.parquet')
