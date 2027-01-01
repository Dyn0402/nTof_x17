"""ontrk.py -- capture tracks that POINT at the capsule (Al cascade, known composition): neighbour plastics etc. per 100 after removal of 12B + cosmics (late share) and unrelated tracks"""
import numpy as np,pandas as pd; d=pd.read_csv('../coinc10/tdata.csv'); r=pd.read_csv('../refcap10/data.csv'); print(r.sel.unique(),r.cl.unique())
U={('P',0):.0065,('P',1):.0022,('W',0):.0062,('W',1):.0027}
for o,s in((0,'on'),(1,'off')):
    q=r[(r.lo>=3)&(r.hi<=16)&(r.sel==s)&(r.cl=='par')].groupby('arm')[['raw','un','late','cap']].sum()
    for k,th in(('P',.5),('W',.3)):
        for rel in(0,1):
            t=0;w=0;v=0
            for a in'AC':
                g=lambda win:d[(d.win==win)&(d.off==o)&(d.kind==k)&(d.th==th)&(d.rel==rel)&(d.arm==a)].iloc[0]; x,l=g(0),g(1); f=q.loc[a]; fl,fu=f.late/f.raw,f.un/f.raw; c=(x.share-fl*l.share-fu*100*U[k,rel])/(1-fl-fu); e=np.hypot(x.err,fl*l.err)/(1-fl-fu); t+=c*f.cap; w+=f.cap; v+=(e*f.cap)**2
                if k=='P' and rel==0: print('   ',s,a,'late fraction %.3f unrelated %.3f'%(fl,fu))
            print(s,k,['nb','op'][rel],'captures %.2f +- %.2f per 100'%(t/w,v**.5/w))
