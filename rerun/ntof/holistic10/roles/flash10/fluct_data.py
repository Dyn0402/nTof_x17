"""fluct_data.py -- pulse-to-pulse variance of the flash charge of chamber A in run_6 (no target, DREAM not saturated): sum of both views, pickup and slow drift removed, noise from the low-voltage steps subtracted; covariance against the distance of the channels splits the part of local deposits from a common part. -> fluct_data.json"""
import sys,json,numpy as np,pandas as pd,os; D='/home/dylan/PycharmProjects/nTof_x17/ntof_gamma_flash/dream_lowgain'; sys.path.insert(0,D); os.chdir(D)
import dl_io as io; from scan_table import cache,channel_mask
ev=pd.read_csv('results/event_classes.csv'); mask=channel_mask(); F={3:'x',4:'y'}; O=[]
def get(dd,f):
    s=f'scan_drift800_resistdrop{dd}'; d=cache('run_6',s,f); e=ev[(ev.run=='run_6')&(ev['sub']==s)].sort_values('i'); return d['area'][:,mask[f]],e.cls.to_numpy(),e.e10.to_numpy(),(d['rmax_win'][:,mask[f]]>=4090)
pk={(f,c):np.mean([get(dd,f)[0][get(dd,f)[1]==c].mean(0) for dd in(270,280,290,300)],0) for f in F for c in('ded','par')}
nz={c:np.mean([np.var(sum((get(dd,f)[0][get(dd,f)[1]==c]-pk[f,c]).sum(1) for f in F),ddof=1) for dd in(270,280,290,300)]) for c in('ded','par')}
rng=np.random.default_rng(1)
def detr(x,p):   # x/p with a straight line in the event number removed
    y=x/p; i=np.arange(len(y)); y=y/y.mean(); return y-np.polyval(np.polyfit(i,y,1),i)+1
for dd in range(100,220,10):
    if dd in(80,210): continue
    X={f:get(dd,f) for f in F}
    for c in('ded','par'):
        k=X[3][1]==c
        if k.sum()<20: continue
        net={f:X[f][0][k]-pk[f,c] for f in F}; p=X[3][2][k]; T=sum(n.sum(1) for n in net.values()); y=detr(T,p); n=len(y)
        rv=(np.sum((y-1)**2)/(n-2))-nz[c]/T.mean()**2; b=[]
        for _ in range(300): j=rng.integers(0,n,n); q=y[j]; b.append(q.var(ddof=1)*(n-1)/(n-2)-nz[c]/T.mean()**2)
        # successive differences (von Neumann): insensitive to slow gain changes
        vn=np.mean(np.diff(y)**2)/2-nz[c]/T.mean()**2; r=dict(drop=dd,cls=c,n=n,rail=float(np.mean([X[f][3][k].mean() for f in F])),mean_fC=float(T.mean()/104.5),rv=rv,e=np.std(b),vn=vn,noise=nz[c]/T.mean()**2,skew=float(((y-1)**3).mean()/((y-1)**2).mean()**1.5),r1=float(np.corrcoef(y[:-1],y[1:])[0,1]))
        for f,v in F.items():
            z=net[f]/p[:,None]; z=z/z.mean(0); z=z-z.mean(0); w=net[f].mean(0)/net[f].mean(); C=(z*w).T@(z*w)/(n-1); m=C.shape[0]; r['ch_'+v]=float(np.sqrt(np.median(np.diag((z.T@z)/(n-1)))))
            i,j=np.indices(C.shape); far=abs(i-j)>200; r['far_'+v]=float(C[far].mean()); r['loc_'+v]=float((C-C[far].mean()).sum()/m/m)
            for a_ in(5,20,50,100,200): r[f'c{a_}_{v}']=float(C[abs(abs(i-j)-a_)<3].mean()/np.diag(C).mean())
        # x against y sums: local deposits give full correlation, too
        O.append(r)
R=pd.DataFrame(O); os.chdir('/media/ucla/work/ntof_pass2/holistic10/flash10'); R.to_json('fluct_data.json',orient='records',indent=1); pd.set_option('display.width',260); pd.set_option('display.max_columns',50); print(R.round(4).to_string())
q=R[R.drop.between(120,190) if False else (R['drop']>=120)&(R['drop']<=180)]
for c,s in q.groupby('cls'):
    w=1/s.e**2
    for k in('rv','vn'): m=np.average(s[k]); print(c,k,'mean rel. variance %.4f +- %.4f -> rms %.1f %%'%(m,s[k].std()/len(s)**.5,100*m**.5))
    print(c,'local part from distance: x %.4f y %.4f ; common x %.4f y %.4f'%tuple(s[[ 'loc_x','loc_y','far_x','far_y']].mean()))
