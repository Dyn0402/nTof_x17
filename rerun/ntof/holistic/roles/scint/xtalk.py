"""Excess of pulses in every channel around large pulses of a seed channel, t>20 ms. seeds: plastic > 400 mV, wall end > 60 mV, liquid > 60 mV. -> xtalk.csv (excess per seed in +-60 ns, off window -1000..-300), afterpulse.csv"""
import pandas as pd,numpy as np,glob
F=[f for f in sorted(glob.glob('pulses/run*_[0-9]*.parquet')) if 'bunch' not in f][:12]
name=lambda f,a,c:f'{"WPL"[f]}{"ABCD"[a]}{c}'
D=[]
for j,f in enumerate(F):
    P=pd.read_parquet(f,columns=['fam','arm','ch','bunch','tof','t','amp'],filters=[('t','>',20.)]); P['bunch']+=j*10000; D.append(P)
P=pd.concat(D,ignore_index=True); P['k']=P.bunch.astype('f8')*1e9+P.tof; ch={k:g.sort_values('k')[['k','amp','t']].to_numpy() for k,g in P.groupby(['fam','arm','ch'])}
R=[];A=[]
for s,X in ch.items():
    thr={0:60,1:400,2:60}[s[0]]; m=X[:,1]>thr; k=X[m,0]; iso=np.r_[True,np.diff(k)>3000]; k=k[iso]; am=X[m,1][iso]
    for q,Y in ch.items():
        if q==s: 
            # afterpulses: per seed in windows
            c=[(np.searchsorted(Y[:,0],k+hi)-np.searchsorted(Y[:,0],k+lo)).mean() for lo,hi in((15,60),(60,75),(75,90),(90,300),(300,1000),(1000,3000),(-3000,-1000))]; A.append((name(*s),len(k),*c)); continue
        on=(np.searchsorted(Y[:,0],k+60)-np.searchsorted(Y[:,0],k-60)).mean(); off=(np.searchsorted(Y[:,0],k-300)-np.searchsorted(Y[:,0],k-1000)).mean()*120/700
        i=np.clip(np.searchsorted(Y[:,0],k-60),0,len(Y)-1); hit=(Y[i,0]<k+60); R.append((name(*s),name(*q),len(k),on-off,np.sqrt(on/len(k)),off,np.median(Y[i[hit],1]) if hit.any() else np.nan,np.median(Y[i[hit],1]/am[hit]) if hit.any() else np.nan,np.median(Y[i[hit],0]-k[hit]) if hit.any() else np.nan,np.subtract(*np.percentile(Y[i[hit],0]-k[hit],[75,25])) if hit.any() else np.nan))
R=pd.DataFrame(R,columns=['seed','probe','n','excess','err','off','med_amp','med_ratio','med_dt','iqr_dt']); R.to_csv('xtalk.csv',index=False); A=pd.DataFrame(A,columns=['ch','n','15-60','60-75','75-90','90-300','300-1000','1000-3000','pre3000-1000']); A.to_csv('afterpulse.csv',index=False)
print(A.round(3).to_string()); sa=R.seed.str[1];pa=R.probe.str[1]
print('OTHER ARM, largest'); q=R[sa!=pa].assign(z=lambda d:d.excess/d.err); print(q.sort_values('z',ascending=False).head(25).round(4).to_string())
M=R.pivot(index='seed',columns='probe',values='excess')
for a in 'ABCD': c=[x for x in M.columns if x[1]==a]; print(M.loc[c,c].round(3).to_string())
print('same arm wall seeds: amplitude ratio neighbours'); print(R[(R.seed.str[0]=='W')&(R.probe.str[0]=='W')&(sa==pa)][['seed','probe','excess','med_amp','med_ratio','med_dt']].round(3).to_string())
