"""x4.py -- is the pattern over the columns stable? Same columns, first fit without bootstrap, data split: even/odd runs, two energy halves. -> x4.csv"""
from beamw import *; import lib11; O=[]
C=pd.read_csv('cols.csv')
for a in 'ACD':
    d,q=dat(a),load(a); s=(q.s0+q.e).to_numpy(float); w0=weight(q,VAR['page'])
    for r in C[C.arm==a].itertuples():
        o=dict(arm=a,lo=r.lo2,hi=r.hi2)
        for nm,f,e in(('all',d.E>0,(3,9)),('even',d.rn%2==0,(3,9)),('odd',d.rn%2==1,(3,9)),('E3-4.5',d.E>0,(3,4.5)),('E4.5-9',d.E>0,(4.5,9))):
            k=(d.x.between(r.lo2,r.hi2)&f&d.E.between(*e)).to_numpy(); j=(q.x.between(r.lo2,r.hi2)&q.E.between(*e)).to_numpy(); o[nm]=lib11.fitb_old(d.s[k].to_numpy(),s[j],ew(d.E[k],q.E[j],w0[j]),q.id[j].to_numpy())['V']
        O.append(o)
O=pd.DataFrame(O); O.to_csv('x4.csv',index=False); print(O.round(0).to_string())
