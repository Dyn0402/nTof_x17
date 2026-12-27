import pandas as pd,numpy as np
C=pd.read_parquet('recov_ch.parquet'); P=pd.read_parquet('recov_pulse.parquet'); C=C[C.live]; N={3:'A x',4:'A y',7:'C x',8:'C y',1:'D x',2:'D y'}
K=C[~C.key.str.contains('run_161|run_76')]
print('STABILITY: correlation of lnT channel pattern between runs, median over pairs; scale of runs')
for (f,c),g in K.groupby(['feu','cls']):
    M=g.pivot(index='ch',columns='key',values='lnT').dropna(); M=M[(M.median(1)>np.log(1.7))]; 
    if len(M)<30: print(N[f],c,'only',len(M),'channels above 1.7 ms'); continue
    r=np.corrcoef(M.T); iu=np.triu_indices(len(r),1); R=M.sub(M.median(1),axis=0); s=R.median(); res=R.sub(s); print(N[f],c,len(M),'corr %.3f min %.3f'%(np.median(r[iu]),r[iu].min()),'scale of the runs exp: min %.2f max %.2f sd %.3f'%(np.exp(s.min()),np.exp(s.max()),s.std()),'channel residual rms %.3f'%(1.4826*np.median(np.abs(res.to_numpy()))))
M=K.pivot_table(index=['feu','ch'],columns=['cls'],values='lnT',aggfunc='median'); M=M[(M.par>np.log(1.7))]; M['r']=M.ded-M.par; print('EXPONENT ln(T_ded/T_par)/ln(I ratio 2.07) per view:',(M.r/np.log(840/405)).groupby('feu').describe()[['count','25%','50%','75%']].round(2).to_string())
s=K.groupby(['key','feu','cls']).lnT.median().unstack(['feu','cls']); print(np.exp(s).round(1).to_string())
