"""D group 4 is left out: its edge lies above its MIP peak, so the median carries no gain information. The medians in stab.py use a window fixed in mV, so a gain change moves them by less than itself. Sensitivity = d ln(median)/d ln(gain) from scaling the amplitudes of run_100 by 1.05 (events that enter from below the trigger edge are included as far as they exist: window starts at 1.25 edge).
Corrected change = change / sensitivity. -> stab_corrected.csv, fig_stability.png"""
import warnings; warnings.filterwarnings('ignore')
import pandas as pd,numpy as np,glob,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
ED=pd.read_csv('edges.csv'); EP={(r.arm,r.ch):r.T_eq for r in ED[ED.kind=='plastic'].itertuples()}; EW={(r.arm,r.ch):r.T_eq for r in ED[ED.kind=='wall'].itertuples()}
f=[x for x in glob.glob('/media/ucla/work/ntof_pass2/ana/scint_stack/tracks/*.parquet') if 'run_1' in x][:4]; print(f)
t=pd.concat([pd.read_parquet(x,columns=['arm','t_since_flash_ns','p1_amp_on','p2_amp_on']+[f'w{i}_amp_on' for i in range(1,9)]) for x in f]); t=t[t.t_since_flash_ns>=25e6]; t['arm']=t.arm.astype(str); SE={}
for a,d in t.groupby('arm'):
    P=d[['p1_amp_on','p2_amp_on']].fillna(0).to_numpy(); w=d[[f'w{i}_amp_on' for i in range(1,9)]].fillna(0).to_numpy(); S=w[:,::2]+w[:,1::2]; g=S.argmax(1); sm=S.max(1); rel=(P/[EP[a,1],EP[a,2]]).max(1); ew=np.array([EW[a,k] for k in(1,2,3,4)])
    def mp(k,b): x=P[sm>1.3*ew[g],b-1]*k; return np.median(x[(x>1.25*EP[a,b])&(x<3*EP[a,b])])
    def mw(k,j): x=sm[(g==j)&(rel>1.15)]*k; return np.median(x[(x>1.3*ew[j])&(x<4*ew[j])])
    for b in(1,2): SE[f'P{a}{b}']=np.log(mp(1.05,b)/mp(.95,b))/np.log(1.05/.95)
    for j in range(4): SE[f'W{a}{j+1}']=np.log(mw(1.05,j)/mw(.95,j))/np.log(1.05/.95)
SE.pop('WD4'); R=pd.read_csv('stab.csv'); R=R[R.ch.isin(SE)&(R.run>=84)].sort_values('run'); O=[]
for c,q in R.groupby('ch'):
    a,b=q[q.run<=104],q[q.run>=145]; m=lambda z:np.average(z.med,weights=1/z.err**2); e=lambda z:1/np.sqrt((1/z.err**2).sum())/z.med.mean(); ch=m(b)/m(a)-1; M=m(q); r=q.med/M-1; O.append(dict(ch=c,sens=SE[c],change=100*ch/SE[c],err=100*np.hypot(e(a),e(b))/SE[c],rms=100*r.std()/SE[c],stat=100*(q.err/M).mean()/SE[c],worst_run=int(q.run.iloc[r.abs().argmax()]),worst=100*r.iloc[r.abs().argmax()]/SE[c],worst_sig=(r/(q.err/M)).iloc[r.abs().argmax()]))
O=pd.DataFrame(O); O.to_csv('stab_corrected.csv',index=False); print(O.round(2).to_string())
fig,ax=plt.subplots(1,2,figsize=(13,4.6),sharey=True)
for x,pre in zip(ax,'PW'):
    for i,(c,q) in enumerate(R[R.ch.str[0]==pre].groupby('ch')): m=np.average(q.med[q.run<=104],weights=1/q.err[q.run<=104]**2); x.errorbar(q.run+.08*i,1+(q.med/m-1)/SE[c],q.err/m/SE[c],fmt='o',ms=3,lw=.7,color=plt.cm.tab20(i%20),label=c[1:])
    x.axhspan(.97,1.03,color='.93',zorder=0); x.set_xlabel('DREAM run'); x.legend(ncol=8,fontsize=8,loc='lower center',frameon=False); x.set_title({'P':'plastic bars','W':'wall groups'}[pre],fontsize=11); x.set_ylim(.8,1.15)
ax[0].set_ylabel('gain / mean of runs 84-104'); fig.tight_layout(); fig.savefig('fig_stability.png',dpi=130)
