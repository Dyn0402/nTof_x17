"""ratios.py -- triggers per pulse in time bins, 3.6 MeV common plastic edge, 12B removed, arms A and C (gain-safe for all targets) and A-D -> ratios.csv (ratio to 3He of 15-16 July)"""
from topo import *
F={'none':.154,'B4C':.314,'3He':.90,'Pb a':.72,'Pb b':.875,'3He prod':1.}; TB=np.array([.5,.7,1,1.43,2.02,2.85,4.03,5.7,8.06,11.4,16.1]); ex=lambda a,b:np.exp(-a/29.14)-np.exp(-b/29.14)
def cnt(c,arms):
    P,H,Q,TE,AE=X[c]; N=np.zeros(len(TB)-1); S=np.zeros(len(TB)-1); L=0
    for a in arms:
        q,e,w,m,_=trig(P,c,a,0); t=np.asarray(q['t']); N+=np.histogram(t,TB)[0]; L+=((t>=30)&(t<79)).sum()
    return N/Q.sum(),N**.5/Q.sum(),L/Q.sum()
O=[]
for nm,arms in(('AC',[0,2]),('ABCD',[0,1,2,3])):
    lt=cnt('3He prod',arms)[2]/ex(30,79); V={}
    for c in F:
        if nm=='ABCD' and c=='none': continue
        n,e,_=cnt(c,arms); V[c]=(n-F[c]*lt*np.array([ex(a,b) for a,b in zip(TB,TB[1:])]),e)
    for c in V:
        r=V[c][0]/V['3He'][0]; er=abs(r)*np.hypot(V[c][1]/V[c][0],V['3He'][1]/V['3He'][0])
        O+=[dict(arms=nm,cfg=c,t0=TB[i],t1=TB[i+1],E=E_of_t((TB[i]*TB[i+1])**.5),rate=V[c][0][i],e_rate=V[c][1][i],r=r[i],e_r=er[i]) for i in range(len(r))]
O=pd.DataFrame(O); O.to_csv(D+'ratios.csv',index=False); print(O.pivot_table(index=['arms','t0'],columns='cfg',values='r',sort=False).round(3).to_string()); print(O.pivot_table(index=['arms','t0'],columns='cfg',values='rate',sort=False).round(2).to_string())
