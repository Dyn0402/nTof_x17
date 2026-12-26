"""muacc.py [tables dir] -- counter acceptance without 12B: beam-off wall x plastic coincidences per bar above common energies (scint_cal), run_149 and all beam-off files. Muons see all arms alike (A faces C, B faces D). -> muacc.csv"""
import sys,numpy as np,pandas as pd; N='/media/dylan/data/x17/holistic2/yield/escale2/'; sys.path.insert(0,N); import scint_cal as S
c=pd.read_parquet(N+'red/cosm.parquet'); T=c.ms_total.iloc[0]/1e3; ARM='ABCD'; R=[]; W=np.array([[S.edge(f'W{a}{g}') for g in(1,2,3,4)] for a in ARM]); wm=(c[['s0','s1','s2','s3']].to_numpy()/W[c.arm.to_numpy(int)]).max(1)
E=np.stack([np.where(c.arm==i,0,0)*0. for i in range(1)],1)
for i,a in enumerate(ARM):
    q=(c.arm==i).to_numpy(); e=np.stack([S.plastic_MeV(c[f'p{b}'].to_numpy()[q],f'{a}{b}')[0] for b in(1,2)],1); w=wm[q]>1.15
    for ec in(2.,2.6,3.3,4,5,6):
        for b in(0,1,'arm'):
            m=(e.max(1)>ec) if b=='arm' else (e[:,b]>ec)&(e[:,b]>=e[:,1-b]); n=(m&w).sum(); R.append(dict(arm=a,bar='arm' if b=='arm' else f'{a}{b+1}',E=ec,n=n,hz=n/T,err=n**.5/T))
R=pd.DataFrame(R); R.to_csv('muacc.csv',index=False); print('live s',T); p=R[R.bar=='arm'].pivot(index='E',columns='arm',values='hz'); e=R[R.bar=='arm'].pivot(index='E',columns='arm',values='err'); print(p.round(3).to_string()); print(e.round(3).head(2).to_string()); print('A/C',(p.A/p.C).round(3).to_dict(),'D/B',(p.D/p.B).round(3).to_dict(),'(A+D)/(B+C)',((p.A+p.D)/(p.B+p.C)).round(3).to_dict()); print(R[R.bar!='arm'].pivot(index='E',columns='bar',values='hz').round(3).to_string())
