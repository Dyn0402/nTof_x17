"""mon.py -- PKUP and SILI per proton against time, per run -> mon.csv"""
import numpy as np,pandas as pd,glob,re
R=[]
for f in sorted(glob.glob('mon/mon_*.npz')):
    z=np.load(f); r=int(re.search(r'(\d+)\.npz',f)[1]); pi,a,ar=z['PulseIntensity'],z['amp'],z['area']; k=(pi>1e12)&(a>0); 
    if k.sum()<50: continue
    d=dict(run=r,date=int(np.median(z['date'])),n=int(k.sum()),protons=pi[k].sum(),f_ded=float((pi[k]>6e12).mean())); x=ar[k]/pi[k]*1e12
    for q,m in(('par',pi[k]<6e12),('ded',pi[k]>6e12)): d['pk_'+q]=np.median(x[m]) if m.sum()>20 else np.nan; d['rms_'+q]=1.4826*np.median(np.abs(x[m]-np.median(x[m])))/np.median(x[m]) if m.sum()>20 else np.nan
    if 'SH' in z.files:
        H=z['SH']; b=np.isin(z['BunchNumber'],z['Su'])&(pi>1e12); P=pi[b].sum(); e=np.arange(3,8.05,.1); c=(e[1:]+e[:-1])/2
        for n,lo,hi in(('fast',4,5),('epi',5.,6.),('mid',6.,6.9),('th',6.9,7.9)): m=(c>lo)&(c<hi); y=H[:,m][:,:,12:].sum((1,2)); d['S_'+n]=y.sum()/P*1e12; d['eS_'+n]=y.sum()**.5/P*1e12; [d.__setitem__(f'S{i}_{n}',y[i]/P*1e12) for i in range(1,5)]
    R.append(d)
R=pd.DataFrame(R).sort_values('run'); R.to_csv('mon.csv',index=False); print(R[['run','date','n','f_ded','pk_par','rms_par','pk_ded','S_epi','S_mid','S_th','eS_th','S1_th','S2_th','S3_th','S4_th']].round(3).to_string())
