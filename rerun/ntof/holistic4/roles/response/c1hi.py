"""c1hi.py -- plastic pulses above 8 MeV per bar: time spectra in beam windows (accidentals subtracted), windows without protons, beam-off. E of the lifetime analysis (its own old response). -> c1hi.csv"""
import os,sys; R=os.getcwd()+'/'; os.chdir('../halflife/r2'); sys.path.insert(0,'.'); import base as B, numpy as np,pandas as pd; os.chdir(R); BN='A1 A2 B1 B2 C1 C2 D1 D2'.split(); O=[]
zb=pd.read_parquet(B.O+'zero.parquet'); w=B.W; print(w.columns.tolist(),zb.columns.tolist(),'offruns',sorted(B.off.run.unique())[:4],'...',len(B.off)); pf=w[(w.q<=.1)&w.beam&w.run.isin(B.RUN)]; print('no-proton windows in beam runs',len(pf),'beam windows',len(B.bw)); zp=zb[zb.beam&(zb.t<80)&zb.run.isin(B.RUN)]
for E in((5.,7.),(7.,8.),(8.,9.),(9.,10.),(10.,13.),(13.,20.)):
    for i,b in enumerate(BN):
        d=B.data(E=E,t=(20,79),bars=[i]); n,a=d['n'],d['acc']; T=d['T']; s=lambda x,y:n[(T[:-1]>=x)&(T[1:]<=y)].sum(); nb=d['nb']; off=B.OFF[i,B.es(*E)].sum()/B.TOFF; k=(zp.i==i)&(zp.E>=E[0])&(zp.E<E[1])
        O.append(dict(E=f'{E[0]:g}-{E[1]:g}',bar=b,r20_30=s(20,30)/nb/.01,r60_79=s(60,79)/nb/.019,off=off,eoff=off/max(B.OFF[i,B.es(*E)].sum(),1)**.5,noproton=k.sum()/max(len(pf),1)/.08,enop=k.sum()**.5/max(len(pf),1)/.08))
O=pd.DataFrame(O); O['ratio']=(O.r60_79-O.off)/(O.r20_30-O.off); O['exp']=np.exp(-(60-20)/29.2)*np.mean(np.exp(-np.arange(0,19)/29.2))/np.mean(np.exp(-np.arange(0,10)/29.2)); O.to_csv('c1hi.csv',index=False); print(O.round(4).to_string(index=False))
