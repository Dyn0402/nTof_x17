"""Per run: median plastic (mV) of pointing 12B-type events >= 25 ms above 1.25 edge and below 3 edge, wall group median above 1.3 edge, end amplitudes. A, C (dca<40), D, B any track. -> stab.csv, fig_stability.png"""
import warnings; warnings.filterwarnings('ignore')
import pandas as pd,numpy as np,glob
ED=pd.read_csv('edges.csv'); EP={(r.arm,r.ch):r.T_eq for r in ED[ED.kind=='plastic'].itertuples()}; EW={(r.arm,r.ch):r.T_eq for r in ED[ED.kind=='wall'].itertuples()}
cols=['run','subrun','event_id','arm','t_since_flash_ns','p1_amp_on','p2_amp_on']+[f'w{i}_amp_on' for i in range(1,9)]; R=[]
for f in sorted(glob.glob('/media/ucla/work/ntof_pass2/ana/scint_stack/tracks/*.parquet')):
    t=pd.read_parquet(f,columns=cols); t=t[t.t_since_flash_ns>=25e6]; t['arm']=t.arm.astype(str); t=t.drop_duplicates(['subrun','event_id','arm']); run=int(str(t.run.iloc[0])[4:])
    for a,d in t.groupby('arm'):
        P=d[['p1_amp_on','p2_amp_on']].fillna(0).to_numpy(); w=d[[f'w{i}_amp_on' for i in range(1,9)]].fillna(0).to_numpy(); S=w[:,::2]+w[:,1::2]; g=S.argmax(1); rel=(P/[EP[a,1],EP[a,2]]).max(1); sm=S.max(1)
        for b in(1,2):
            x=P[(sm>1.3*np.array([EW[a,k] for k in(1,2,3,4)])[g]),b-1]; x=x[(x>1.25*EP[a,b])&(x<3*EP[a,b])]; 
            if len(x)>150: R.append((run,f'P{a}{b}',np.median(x),1.25*x.std()/np.sqrt(len(x)),len(x)))
        for k in range(4):
            q=(g==k)&(rel>1.15)&(sm>1.3*EW[a,k+1])&(sm<4*EW[a,k+1])
            if q.sum()>150:
                R.append((run,f'W{a}{k+1}',np.median(sm[q]),1.25*sm[q].std()/np.sqrt(q.sum()),q.sum()))
                for e in(0,1): v=w[q,2*k+e]; R.append((run,f'w{a}{2*k+1+e}',np.median(v),1.25*v.std()/np.sqrt(len(v)),len(v)))
R=pd.DataFrame(R,columns=['run','ch','med','err','n']); R.to_csv('stab.csv',index=False); O=[]
for c,q in R[R.run>=84].groupby('ch'):
    m=np.average(q.med,weights=1/q.err**2); y=q.med/m; e=q.err/m; p,cov=np.polyfit(q.run-120,y,1,w=1/e,cov='unscaled'); first,last=q[q.run<=100],q[q.run>=150]; O.append(dict(ch=c,med=m,rms=y.std(),stat=np.sqrt((e**2).mean()),change=last.med.mean()/first.med.mean()-1,pre79=R[(R.ch==c)&(R.run<84)].med.mean()/m-1))
O=pd.DataFrame(O).set_index('ch'); O.to_csv('stab_summary.csv'); print((O*[1,100,100,100,100]).round(2).T.to_string()); 
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; fig,ax=plt.subplots(1,2,figsize=(13,4.6),sharey=True)
for x,pre in zip(ax,'PW'):
    for i,(c,q) in enumerate(R[R.ch.str[0]==pre].groupby('ch')): m=q[(q.run>=84)&(q.run<=104)].med.mean(); x.errorbar(q.run,q.med/m,q.err/m,fmt='o-',ms=3,lw=.7,color=plt.cm.tab20(i%20),label=c[1:])
    x.axhspan(.98,1.02,color='.92'); x.set_xlabel('DREAM run'); x.legend(ncol=4,fontsize=8); x.set_title({'P':'plastic bars','W':'wall groups (sum of the two ends)'}[pre],fontsize=11); x.set_ylim(.9,1.08)
ax[0].set_ylabel('median amplitude / mean of runs 84-104'); fig.tight_layout(); fig.savefig('fig_stability.png',dpi=130)
