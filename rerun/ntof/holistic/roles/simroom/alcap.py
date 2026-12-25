"""alcap.py -- captures per nominal pulse in every Al part and in Cu/F/Si/V materials, all arrival times: hall + bound H, thermal + 2 eV-100 keV + 0.1-20 MeV -> alcap.csv"""
import pandas as pd,glob,re
S={'room':('test/room_*_tally.csv',5.33e6),'roomhi':('test/roomhi_*_tally.csv',9.45e6),'roomfast':('test/roomfast_*_tally.csv',1.70e7)}
W=[]
for k,(p,N) in S.items():
    f=sorted(glob.glob(p)); D=pd.concat([pd.read_csv(x) for x in f]); n=D.n.sum(); D=D[D.proc.str.contains('nCapture|inelastic|Inelastic',na=False)]; print(k,len(f),'files, neutrons',n, sorted(D.proc.unique()))
    g=D[D.proc=='nCapture'].groupby('vol').n.sum(); W.append(pd.DataFrame({k:g*N/n,'n_'+k:g}))
T=pd.concat(W,axis=1).fillna(0); T['tot']=T.room+T.roomhi+T.roomfast; T['err']=sum(T['n_'+k]*(T[k]/T['n_'+k].clip(lower=1))**2 for k in S)**.5
T.to_csv('alcap.csv'); print(T.sort_values('tot',ascending=False).head(75).round(1).to_string())
