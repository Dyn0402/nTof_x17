"""Q1 truth: scattering of 12B electrons inside the drift gas from the Geant4 steps (b12_cfrp_ear2_g3163d6b_m2, steps_b12).
One row per track that crosses the full gap: ke at entry, straight-line direction change (entry third / exit third), kink, sagitta."""
import pyarrow.parquet as pq, pandas as pd, numpy as np, sys
F='/media/ucla/work/ntof_pass2/g4lib2/steps_b12/b12_job%03d.parquet'
W1=35.1; W0=35.1-30.0
def tracks(job,nrg=None):
    f=pq.ParquetFile(F%job); out=[]; carry=None
    for i in range(f.num_row_groups if nrg is None else nrg):
        d=f.read_row_group(i,columns=['eventID','trackID','armID','u','v','w','edep','ke']).to_pandas()
        d=d[(d.w>=W0)&(d.w<=W1+.1)]
        k=(d.eventID.to_numpy().astype(np.int64)*1000+d.trackID.to_numpy())*4+d.armID.to_numpy()
        d['k']=k; g=d.groupby('k',sort=False)
        a=g.agg(wmin=('w','min'),wmax=('w','max'),ke=('ke','max'),kemin=('ke','min'),n=('w','size'),E=('edep','sum'))
        good=a[(a.wmin<W0+1.)&(a.wmax>W1-1.)&(a.n>=25)&(a.ke>.15)]
        d=d[d.k.isin(good.index)].copy()
        # bins of depth 2.5 mm: geometric mean position and edep centroid
        d['b']=((d.w-W0)/2.5).astype(int).clip(0,11)
        for q in 'uvw': d['e'+q]=d[q]*d.edep
        b=d.groupby(['k','b'],sort=False).agg(u=('u','mean'),v=('v','mean'),w=('w','mean'),eu=('eu','sum'),ev=('ev','sum'),ew=('ew','sum'),e=('edep','sum'),n=('w','size'))
        r=[]
        for col in ('u','v','w'): b['c'+col]=b['e'+col]/b.e
        piv={c:b[c].unstack() for c in ('u','v','w')}; m=piv['w'].notna().sum(1)>=11
        U,V,Wm=[piv[c][m].to_numpy() for c in ('u','v','w')]; idx=piv['w'][m].index
        res=good.loc[idx].copy()
        for nme,P in (('u',U),('v',V)):
            ok=np.isfinite(P); wt=ok.astype(float); x=np.where(ok,Wm-20.1,0); y=np.where(ok,P,0)
            S=wt.sum(1);Sx=x.sum(1);Sy=y.sum(1);Sxx=(x*x).sum(1);Sxy=(x*y).sum(1)
            t=(S*Sxy-Sx*Sy)/(S*Sxx-Sx**2); c=(Sy-t*Sx)/S
            R=np.where(ok,y-(c[:,None]+t[:,None]*x),np.nan)
            def slope(sl):
                xx=np.where(ok[:,sl],Wm[:,sl],np.nan); yy=np.where(ok[:,sl],P[:,sl],np.nan)
                xm=np.nanmean(xx,1,keepdims=True); ym=np.nanmean(yy,1,keepdims=True)
                return np.nansum((xx-xm)*(yy-ym),1)/np.nansum((xx-xm)**2,1)
            t1,t2,ta,tb=slope(slice(0,3)),slope(slice(9,12)),slope(slice(0,6)),slope(slice(6,12))
            res['t'+nme]=t; res['dend_'+nme]=t2-t1; res['dhalf_'+nme]=tb-ta; res['rms_'+nme]=np.sqrt(np.nanmean(R**2,1))
            q=(x/15.)**2-1/3.; q=np.where(ok,q,0); qm=(q*wt).sum(1)/S; res['sag_'+nme]=np.nansum(R*(q-qm[:,None]),1)/np.sum(((q-qm[:,None])*wt)**2,1)
        out.append(res)
    return pd.concat(out)
if __name__=='__main__':
    T=tracks(0,38); T.to_parquet('scat_truth.parquet'); T['th']=1.
    print(len(T)); s68=lambda x:(np.nanquantile(x,.84)-np.nanquantile(x,.16))/2
    sel=(T.tu.abs()<.5)&(T.tv.abs()<.5); L=[]
    for lo,hi in ((.2,.4),(.4,.7),(.7,1.4),(1.4,2.6),(2.6,4),(4,6),(6,9),(9,13.5)):
        d=T[sel&T.ke.between(lo,hi)]; k=d.ke.median(); p=np.sqrt(k*k+2*k*.511); bp=p*p/(k+.511); H=13.6/bp*np.sqrt(3./11762)*(1+.038*np.log(3./11762/ (p/(k+.511))**2))
        r=dict(ke=k,n=len(d),highland_mrad=1e3*H)
        for c,f in (('dend',1e3),('dhalf',1e3),('sag',1),('rms',1)):
            v=np.r_[d[c+'_u'],d[c+'_v']]; r[c]=f*(np.median(v) if c=='rms' else s68(v)); 
        v=np.r_[d.sag_u,d.sag_v]; r['f_sag>1mm']=np.mean(abs(v)>1.); L.append(r)
    R=pd.DataFrame(L); print(R.round(3).to_string()); R.to_csv('scat_truth.csv',index=False)
