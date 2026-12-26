"""riseq.py -- the rise in three periods at matched gain: before 28 July (P1), 28 July - 6 August (P2), 7-10 August (P3). Ratios with stat errors; captures 4-12 ms, 12B 30-79 ms; even/odd epochs are not used, both halves of the arms are shown. -> riseq.csv"""
import pandas as pd,numpy as np
R=pd.read_csv('rise.csv'); D=pd.read_csv('../../holistic/yields/drift.csv').drop_duplicates('ep').set_index('ep').Q; P={'P1':['22-26 Jul','27-28 Jul'],'P2':['28-30 Jul','30 Jul-1 Aug','1-4 Aug','4-6 Aug'],'P3':['7-10 Aug']}; WI=dict(captures=['4-8','8-12'],B12=['30-40','40-79']); rows=[]
def rate(eps,ws,arms): d=R[R.ep.isin(eps)&R.w.isin(ws)&R.arm.isin(list(arms))]; q=d.ep.map(D); return (d.y*q).sum()/D[eps].sum(),np.sqrt(((d.e*q)**2).sum())/D[eps].sum()
for arms in('ABCD','ABC','A','B','C','D'):
    for w,ws in WI.items():
        v={p:rate(e,ws,arms) for p,e in P.items()}; f=lambda a,b:(v[b][0]/v[a][0]-1,v[b][0]/v[a][0]*np.hypot(v[a][1]/v[a][0],v[b][1]/v[b][0])); a,b=f('P1','P2'),f('P2','P3'); rows.append(dict(arms=arms,what=w,step_28Jul=100*a[0],e1=100*a[1],step_7Aug=100*b[0],e2=100*b[1]))
X=pd.DataFrame(rows); X.to_csv('riseq.csv',index=False); print(X.round(1).to_string())
