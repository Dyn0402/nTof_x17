import pandas as pd,numpy as np
C=pd.read_parquet('recov_ch.parquet'); C=C[C.live]; K=C[~C.key.str.contains('run_161|run_76')&(C.cls=='ded')]; AR={3:'A',4:'A',7:'C',8:'C',1:'D',2:'D'}
g=pd.read_csv('/home/dylan/PycharmProjects/nTof_x17/rerun/ntof/pass2/r4/cal/gain_tag.csv').set_index(['tag','arm']).g; R=[]
for f,q in K.groupby('feu'):
    M=q.pivot(index='ch',columns='key',values='lnT').dropna(); M=M[M.median(1)>np.log(2)]; s=M.sub(M.median(1),axis=0).median()
    for k,v in s.items(): R.append(dict(feu=f,arm=AR[f],key=k,s=v,g=g.get((k[-16:],AR[f]),np.nan)))
R=pd.DataFrame(R); W=R.pivot(index='key',columns='feu',values='s'); print(W.corr().round(2).to_string())
for f,q in R.groupby('feu'): q=q.dropna(); p=np.polyfit(q.g,q.s,1); print(f,'corr with ln gain %.2f slope %.2f rest rms %.3f of %.3f'%(np.corrcoef(q.g,q.s)[0,1],p[0],np.std(q.s-np.polyval(p,q.g)),q.s.std()))
Z=W.copy(); Z['gA']=R[R.feu==3].set_index('key').g; Z['gC']=R[R.feu==7].set_index('key').g; Z['gD']=R[R.feu==1].set_index('key').g; print(Z.round(3).to_string())
