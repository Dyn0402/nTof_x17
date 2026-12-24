"""Random wall x plastic coincidences from off-window singles rates; accidental-subtracted other-arm activity in data; plastic spectrum table."""
import pandas as pd,numpy as np
WT={0:26.,1:35.,2:38.,3:37.}; PT={0:112.,1:136.,2:151.,3:130.}; N={0:'A',1:'B',2:'C',3:'D'}
D=pd.read_parquet('data_alltrig.parquet'); nev=D.groupby('sub').eventId.nunique().sum()
gm=D[[f'g{i}_on' for i in range(4)]].max(axis=1);go=D[[f'g{i}_off' for i in range(4)]].max(axis=1);pm=D[['p1_on','p2_on']].max(axis=1);po=D[['p1_off','p2_off']].max(axis=1)
w=D.arm.map(WT);p=D.arm.map(PT); fired=(gm>=w)&(pm>=p); print('events',nev,'arms fired/ev',fired.sum()/nev)
d=[];
for a in range(4):
    m=D.arm==a; rw=((go>=w)&m).sum()/nev/160e-9; rp=((po>=p)&m).sum()/nev/160e-9; f=(fired&m).sum()/nev
    print(N[a],f'fired share {f:.3f}  wall singles {rw:.0f} Hz, plastic singles {rp:.0f} Hz -> random 2*20ns coincidence {2*20e-9*rw*rp:.4f} Hz')
D['f']=fired; F=D[fired].groupby(['sub','eventId']).arm.agg(['first','size']).reset_index(); 
O=D.merge(F[F['size']==1][['sub','eventId','first']],on=['sub','eventId']); O=O[O.arm!=O['first']]; n=(F['size']==1).sum()
G=np.where(O.arm==0,92.8,np.where(O.arm==2,129.6,np.where(O.arm==3,124.6,120.)))
on=(O[[f'g{i}_on' for i in range(4)]].max(axis=1)/G>=.285); of=(O[[f'g{i}_off' for i in range(4)]].max(axis=1)/G>=.285); opp=((O.arm-O['first']).abs()==2)
for l,m in (('opposite',opp),('adjacent (two arms)',~opp)): print('other arm wall>=0.6 MIP',l,f'on {(on&m).sum()/n*100:.3f}% off {(of&m).sum()/n*100:.3f}%')
A=pd.read_parquet('g4_arms.parquet'); s={0:3,1:1,2:0,3:2}; A['arm']=A.arm.map(s); A['ev']=A.fn.astype('int64')*10**8+A.event
g=A.gm>=.285; t=A[(A.gm>=.285)&(A.pm>=2.5)].groupby('ev').arm.agg(['first','size']).reset_index(); t=t[t['size']==1]; Q=A.merge(t,on='ev'); Q=Q[(Q.arm!=Q['first'])&(Q.gm>=.285)]; o=(Q.arm-Q['first']).abs()==2
print(f'G4 n={len(t)} opposite {o.sum()/len(t)*100:.3f}+-{np.sqrt(o.sum())/len(t)*100:.3f}% adjacent {(~o).sum()/len(t)*100:.3f}+-{np.sqrt((~o).sum())/len(t)*100:.3f}%')
