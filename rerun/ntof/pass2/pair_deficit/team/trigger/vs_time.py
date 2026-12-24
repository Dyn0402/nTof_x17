"""Per trigger, vs time since the flash: >=2 wall groups in the firing arm, wall tail, other-arm wall, plastic spectrum."""
import pandas as pd,numpy as np
W={0:92.77,1:120.,2:129.62,3:124.64}; K={(0,1):38.55,(0,2):42.87,(2,1):71.22,(2,2):68.25,(3,1):45.64,(3,2):58.01,(1,1):50.,(1,2):50.}
D=pd.read_parquet('data_alltrig_t5.parquet'); D=D[D.arm!=1].copy()
G=D[[f'g{i}_on' for i in range(4)]].to_numpy()/D.arm.map(W).to_numpy()[:,None]; Go=D[[f'g{i}_off' for i in range(4)]].to_numpy()/D.arm.map(W).to_numpy()[:,None]
P=np.maximum(D.p1_on/D.arm.map({a:K[a,1] for a in range(4)}),D.p2_on/D.arm.map({a:K[a,2] for a in range(4)})).to_numpy()
gm=G.max(1); f=(gm>=.305)&(P>=3.2); n2=(G>=.285).sum(1)>=2; far=((G[:,0]>=.285)&(G[:,2]>=.285))|((G[:,1]>=.285)&(G[:,3]>=.285))|((G[:,0]>=.285)&(G[:,3]>=.285)); acc=(Go>=.285).any(1)
B=[5,7,10,12,15,20,25,30,40,50,60,75]; R=[]
for lo,hi in zip(B[:-1],B[1:]):
    m=f&(D.t>=lo).to_numpy()&(D.t<hi).to_numpy(); n=m.sum(); q=P[m]
    e=lambda x:f'{x[m].mean()*100:6.2f}+-{np.sqrt(x[m].sum())/n*100:.2f}'
    R.append(dict(ms=f'{lo}-{hi}',n=n,two=e(n2),far=e(far),acc_off=e(acc),wall16=e(gm>1.6*.4751),q50=np.median(q).round(3),q75=np.quantile(q,.75).round(2),q90=np.quantile(q,.9).round(2),P6=e(P>6),P77=e(P>7.7),P10=e(P>10)))
R=pd.DataFrame(R); print(R.to_string()); R.to_csv('vs_time.csv',index=False)
