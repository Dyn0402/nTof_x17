"""late.py -- data: P(wall in front | plastic) at 25-78 ms (12B part of a fit exp(29.14 ms)+constant in 2 windows) and early, per arm and energy -> wall/pdata.csv"""
import numpy as np,pandas as pd,sys
sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic2/escale'); import scint_cal as SC
d=pd.concat([pd.read_parquet(f'wall/wd_{i}.parquet') for i in(0,1)]); b=pd.concat([pd.read_csv(f'wall/wd_b{i}.csv') for i in(0,1)]); Q=b.ppp.sum(); print('pulses (7e12)',round(Q,1),'bunches',b.nb.sum(),len(d))
ed=np.array([[SC.wall_MeV(SC.edge(f'W{a}{g+1}'),f'{a}{g+1}')[0] for g in range(4)] for a in 'ABCD'])
A=d.arm.to_numpy(); W=[np.any(np.stack([d[f'w{g}_{i}'].to_numpy()>ed[A,g] for g in range(4)],1),1) for i in range(5)]; d['hit']=W[0].astype('f4'); d['acc']=np.mean(W[1:],0).astype('f4')
# one entry per arm and pulse: keep the larger bar
d=d[(d.E>0)&(d.E>=d.Eo.fillna(0))]; T=29.14; ex=lambda a,b:np.exp(-a/T)-np.exp(-b/T)
def cnt(x,a,b): y=x[(x.t>=a)&(x.t<b)]; n=len(y); h=y.hit.sum(); ac=y.acc.sum(); f=ac/max(n,1); net=(h-n*f)/(1-f); return n,net,h
R=[]
for arm in(0,1,2,3,-1):
    q=d if arm<0 else d[d.arm==arm]
    for e0,e1 in((2,2.5),(2.5,3),(3,3.6),(3.6,4.4),(4.4,5.2),(5.2,6.4),(6.4,9),(3,9)):
        z=q[(q.E>=e0)&(q.E<e1)]; n1,p1,h1=cnt(z,25,45); n2,p2,h2=cnt(z,50,78); r=ex(50,78)/ex(25,45); L1,L2=20,28; k=L2/L1   # n1=S+c*20, n2=S r+c*28
        S=lambda x1,x2:(x1*k-x2)/(k-r); eS=lambda x1,x2:np.sqrt(x1*k*k+x2)/(k-r); s,ps=S(n1,n2),S(p1,p2); P=ps/s; eP=np.sqrt(eS(h1,h2)**2*(1-2*P)+(P*eS(n1,n2))**2)/s; c=(n2-s*r)/L2; cp=(p2-ps*r)/L2
        o=dict(arm='ABCD'[arm] if arm>=0 else 'all',E0=e0,E1=e1,late=s/Q,Plate=P,eP=eP,const_ms=c/Q,Pconst=cp/c)
        for a,bb in((1.2,2),(2,4),(4,8),(8,20),(1.2,20)):
            n,p,h=cnt(z,a,bb); f=ex(a,bb)/ex(25,45); n-=s*f+c*(bb-a); p-=ps*f+cp*(bb-a); o[f'n{a}']=n/Q; o[f'P{a}_{bb}']=p/n; o[f'e{a}_{bb}']=np.sqrt(max(h,1))/n
        R.append(o)
R=pd.DataFrame(R); R.to_csv('wall/pdata.csv',index=False); pd.set_option('display.width',250); pd.set_option('display.max_columns',40); print(R[[c for c in R if c[0]!='e' or c=='eP']].round(3).to_string())
