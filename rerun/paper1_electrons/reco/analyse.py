"""analyse.py [variant] -- s68 (68 % of |d - median|, no clipping) of reco minus fitted line and reco minus entry direction, X and Y pooled, bootstrap over events"""
import sys, os, numpy as np, pandas as pd
W='/media/ucla/work/claude-jobs/08e670c7/electrons_reco/out/'; var=sys.argv[1] if len(sys.argv)>1 else 'nom'; A=lambda t:np.degrees(np.arctan(t)); rng=np.random.default_rng(5)
def s68(a): a=a[np.isfinite(a)]; return np.percentile(np.abs(a-np.median(a)),68)
def core(a):
    a=a[np.isfinite(a)]; m,s=np.median(a),s68(a)
    for _ in range(30): k=a[np.abs(a-m)<2*s]; m,s=k.mean(),k.std()/.8796
    return s
def boot(F,arrs,n=400):
    N=arrs[0].shape[0]; b=[F(*[a[i] for a in arrs]) for i in (rng.integers(0,N,N) for _ in range(n))]; return F(*arrs),np.std(b)
out=[]; mu={}
for th in ('0','12'):
    for t in ['toy_'+th,'muon_4000_'+th]+[f'electron_{E}_{th}' for E in (3,4,6,8,12,16)]:
        f=f'{W}{t}_{var}.parquet'
        if not os.path.exists(f): continue
        r=pd.read_parquet(f); g=lambda c:np.stack([pd.to_numeric(r[f'{p}_{c}']).to_numpy(float) for p in 'xy'],1); G=lambda c:np.stack([r[f'{c}_{p}'].to_numpy(float) for p in 'xy'],1)
        ok=np.isfinite(g('tan_theta')); L=A(g('tan_theta'))-A(G('lin')); E=A(g('tan_theta'))-A(G('ent')); S=A(G('lin'))-A(G('ent')); c2=g('chi2')/g('dof')
        if t.startswith('muon'): mu[th]=(L,E,g('q_sum'),np.nanmedian(c2,0),r['ne'].to_numpy())
        q=dict(tag=t,n=len(r),ok=ok.mean(),one=(r.n_tracks==1).mean()); q['L'],q['dL']=boot(s68,[L]); q['E'],q['dE']=boot(s68,[E]); q['S']=s68(S) if 'toy' not in t else 0; q['coreL'],q['dcL']=boot(core,[L],100); q['coreE']=core(E)
        fin=np.isfinite(L); q.update(biasL=np.nanmedian(L),t2=(np.abs(L[fin])>2).mean(),t5=(np.abs(L[fin])>5).mean(),t5E=(np.abs(E[fin])>5).mean(),chi2=np.nanmedian(c2),ne=r['ne'].median(),qx=np.nanmedian(g('q_sum')[:,0]),sat=(g('n_sat_strips')[:,0]>0).mean())
        if th in mu:
            M=mu[th]; q['bad5']=np.nanmean(np.where(np.isfinite(c2),c2>5*M[3],np.nan)); cut=c2<5*M[3]; q['Lq']=s68(np.where(cut,L,np.nan))
            f2=lambda a,b:np.sign(s68(a)-s68(b))*np.sqrt(abs(s68(a)**2-s68(b)**2)); K=min(len(L),len(M[0]))
            q['ratio'],q['dr']=boot(lambda a,b:s68(a)/s68(b),[L[:K],M[0][:K]]); q['extra']=f2(L,M[0])
            q['xhi']=np.sqrt(max((q['L']+1.0*q['dL'])**2-s68(M[0])**2,0)); q['quad']=np.hypot(s68(M[0]),q['S'])
            # muons reweighted to the electron count of this sample
            b=np.quantile(M[4],np.linspace(0,1,11)); h=np.histogram(np.clip(r['ne'],b[0],b[-1]),b)[0]/np.histogram(M[4],b)[0]; w=h[np.clip(np.searchsorted(b,M[4],side='right')-1,0,9)]; k=rng.choice(len(M[4]),20000,p=w/w.sum()); q['muNe']=s68(M[0][k])
        if 'electron' in t:
            B=A(G('exi'))-A(G('ent')); m=np.isfinite(L)&(np.abs(L)<2)&(np.abs(B)<4*s68(B)); q['slope']=np.polyfit(B[m],L[m],1)[0]; q['bend']=abs(q['slope'])*s68(B)
        out.append(q)
o=pd.DataFrame(out); pd.set_option('display.width',250); pd.set_option('display.max_columns',50); print(o.round(3).to_string(index=False)); o.to_csv(f'{W}table_{var}.csv',index=False)
