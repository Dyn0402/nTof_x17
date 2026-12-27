"""collapse.py -- is the recovery time one function of one variable (flash charge)?  Test without knowing the charge: T(dedicated) against T(parasitic) for every strip, all chambers and all voltages of A must follow one curve.
Runs 161 and 76: both pulse types are fitted together there; classes from the pulse factors of the control chamber (161) or of the same chamber (76)."""
import pandas as pd,numpy as np,matplotlib.pyplot as plt
C=pd.read_parquet('recov_ch.parquet'); C=C[C.live]; P=pd.read_parquet('recov_pulse.parquet'); AR={3:'A x',4:'A y',7:'C x',8:'C y',1:'D x',2:'D y'}
K=C[~C.key.str.contains('run_161|run_76')]; M=K.pivot_table(index=['feu','ch'],columns='cls',values='lnT',aggfunc='median').dropna(); m=(M.par>np.log(1.8))&(M.ded<np.log(27)); M=M[m]
rows=[]
e=np.log([1.8,2.5,3.5,5,7,10,14,19,25])
for f,g in M.groupby('feu'):
    for lo,hi in zip(e[:-1],e[1:]):
        q=g[(g.par>=lo)&(g.par<hi)]
        if len(q)>=6: rows.append(dict(view=AR[f],par=np.exp(q.par.median()),ded=np.exp(q.ded.median()),err=np.exp(q.ded.median())*1.25*q.ded.std()/np.sqrt(len(q)),n=len(q)))
R=pd.DataFrame(rows); V=pd.read_csv('voltage_scan.csv'); V=V[(V.feu==3)&(V.drift==700)&(V.V>=540)]
def cls76(k,f):
    p=P[(P.key==k)&(P.feu==f)].set_index('bunch').lng; t=(p.quantile(.05)+p.quantile(.95))/2; return p,t
W=[]
for (k,f),q in C[C.key.str.contains('run_76')].groupby(['key','feu']):
    p,t=cls76(k,f); d,a=p[p>t],p[p<=t]; mm=q.lnT.median(); W.append(dict(key=k[7:36],feu=f,T_ded=np.exp(mm+d.median()),T_par=np.exp(mm+a.median()),nd=len(d),np=len(a)))
W=pd.DataFrame(W); print(W.round(2).to_string()); print(R.round(2).to_string()); R.to_csv('collapse.csv',index=False)
f,ax=plt.subplots(1,2,figsize=(13,4.6)); mk=dict(zip(AR.values(),'osv^DP')); co={'A':'#b5402a','C':'#2a6fb5','D':'#3a8a4a'}
for v,g in R.groupby('view'): ax[0].errorbar(g.par,g.ded,g.err,fmt=mk[v],color=co[v[0]],label=v+' (strips, campaign)')
ax[0].plot(V.T_par,V.T_ded,'k*-',ms=9,lw=.6,label='A x at 540, 550, 560, 570 V (run 161)'); ax[0].plot([1.5,25],[1.5,25],':',c='.6'); ax[0].set(xscale='log',yscale='log',xlabel='recovery time after a parasitic pulse [ms]',ylabel='recovery time after a dedicated pulse [ms]'); ax[0].legend(fontsize=8); ax[0].grid(alpha=.3,which='both')
V=pd.read_csv('voltage_scan.csv'); a=V[(V.feu==3)&(V.drift==700)]; c=V[(V.feu==7)&(V.drift==700)]
ax[1].plot(a.V,a.T_ded,'o-',c='#b5402a',label='A x, dedicated'); ax[1].plot(a.V,a.T_par,'o--',c='#b5402a',mfc='w',label='A x, parasitic'); ax[1].plot(c.V,c.T_ded,'s-',c='#2a6fb5',label='C x (voltage constant), dedicated'); ax[1].plot(c.V,c.T_par,'s--',c='#2a6fb5',mfc='w',label='C x, parasitic'); ax[1].set(yscale='log',xlabel='resistive-strip voltage of A [V]',ylabel='median recovery time [ms]'); ax[1].legend(fontsize=8); ax[1].grid(alpha=.3,which='both'); f.tight_layout(); f.savefig('fig_model.png',dpi=110)
