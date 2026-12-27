import pandas as pd,numpy as np,matplotlib.pyplot as plt
from donors import posmap,FE
C=pd.read_parquet('recov_ch.parquet'); C=C[C.live]; K=C[~C.key.str.contains('run_161|run_76')]
f,ax=plt.subplots(3,2,figsize=(13,9),sharex=True)
for i,a in enumerate('ACD'):
    pm=posmap(a)
    for j,p in enumerate('xy'):
        x=199.29-pm[p] if p=='x' else pm[p]-199.29
        for c,col in (('ded','#b5402a'),('par','#2a6fb5')):
            M=K[(K.feu==FE[a][j])&(K.cls==c)].pivot(index='ch',columns='key',values='lnT'); m=np.exp(M.median(1)); lo,hi=np.exp(M.min(1)),np.exp(M.max(1)); X=x[m.index]; ax[i,j].errorbar(X,m,yerr=[m-lo,hi-m],fmt='.',ms=3,lw=.4,color=col,label={'ded':'dedicated, 8.4e12 protons','par':'parasitic, 4.1e12'}[c])
        ax[i,j].set_ylabel(f'chamber {a}, {p} view\nrecovery time [ms]'); ax[i,j].set_ylim(0,28); ax[i,j].grid(alpha=.3)
ax[0,0].legend(); ax[2,0].set_xlabel('strip position x [mm]'); ax[2,1].set_xlabel('strip position y [mm] (up)'); f.suptitle('Time after the flash when each strip works again: median of 20 acquisitions, bars = smallest and largest'); f.tight_layout(); f.savefig('fig_recovery_strips.png',dpi=110)
V=C[C.key.str.contains('run_161')&(C.feu.isin([3,7]))].copy(); P=pd.read_parquet('recov_pulse.parquet'); P=P[P.key.str.contains('run_161')]; V['V']=V.key.str.extract(r'rA(\d+)').astype(int); V['dr']=V.key.str.extract(r'dA(\d+)').astype(int); R=[]
for (k,fe),q in V.groupby(['key','feu']):
    pc=P[(P.key==k)&(P.feu==7)].set_index('bunch').lng; thr=(pc.min()+pc.max())/2; pg=P[(P.key==k)&(P.feu==fe)].set_index('bunch').lng; ded=pg[pc.reindex(pg.index)>thr]; par=pg[pc.reindex(pg.index)<=thr]; m=q.lnT.median(); R.append(dict(feu=fe,V=q.V.iloc[0],drift=q.dr.iloc[0],T_ded=np.exp(m+ded.median()),T_par=np.exp(m+par.median()),n_ded=len(ded),n_par=len(par),ratio=np.exp(ded.median()-par.median())))
R=pd.DataFrame(R).sort_values(['feu','drift','V']); print(R.round(2).to_string()); R.to_csv('voltage_scan.csv',index=False)
