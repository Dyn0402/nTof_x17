from tab import *; from scipy.special import ndtr; from scipy.optimize import minimize; from scipy.stats import ks_2samp,chi2_contingency
w=pd.read_parquet('sec.parquet'); w=w[~w.graz].copy(); L=15+92.4
for i in '12':
    w['ru'+i]=w['tl'+i]-w['cl'+i]; w['rh'+i]=w['th'+i]-w['ch'+i]; w['mxr'+i]=w[['ru'+i,'rh'+i]].abs().max(axis=1); w['wm'+i]=w['ul'+i]+L*w['tl'+i]; w['wc'+i]=w['ul'+i]+L*w['cl'+i]
s=w[(w.c1.abs()<20)&w.arm2.isin(list('ACD'))].copy(); s['off']=s.mxr2>.2; s['good']=s.mxr2<.1
if __name__=='__main__':
    print('second tracks',len(s),'off',s.off.sum(),'good',s.good.sum(),s.groupby('arm2').off.agg(['size','sum']).T.to_string())
    # wall calibration on trigger tracks (independent use: own wall group of track 1), also free lever
    C={}
    for a in 'ACD':
        q=w[(w.arm1==a)&w.g1.notna()].drop_duplicates(['run','event_id','tag','track_id1']); g=q.g1.to_numpy(int); sg=np.sign(np.corrcoef(q.wm1,g)[0,1])
        def nll(p,x=q,g=g):
            u=sg*(x.ul1+p[2]*x.tl1)-p[0]; lo=-225+100*g; pr=ndtr((lo+100-u)/abs(p[1]))-ndtr((lo-u)/abs(p[1])); return -np.log(.97*pr+.03/4).sum()
        r=minimize(nll,[0,15,L],method='Nelder-Mead',options=dict(maxiter=4000)); b=min((minimize(nll,[o,15,L],method='Nelder-Mead',options=dict(maxiter=4000)) for o in (-40,-20,0,20,40)),key=lambda r:r.fun); C[a]=(sg,*b.x); print('wall',a,'n',len(q),'sign %d offset %.1f sigma %.1f lever %.0f (nominal %.0f)'%(sg,*b.x,L))
    def LL(q,a,t,p,sig,lev=L): sg,of,_,_=C[a]; u=sg*(q.ul2+lev*t)-of; g=q.g2.to_numpy(int); lo=-225+100*g; return np.log(.95*(ndtr((lo+100-u)/sig)-ndtr((lo-u)/sig))+.05/4)
    for a in 'ACD':
        for nm,k in (('good',s.good),('mid',~s.good&~s.off),('off',s.off),('off, side view>.2',s.ru2.abs()>.2)):
            q=s[k&(s.arm2==a)&s.g2.notna()]; o=[]
            for sig in (15,25,35): d=LL(q,a,q.tl2,0,sig)-LL(q,a,q.cl2,0,sig); o.append('%d: %+.1f +- %.1f'%(sig,d.sum(),d.std()*len(d)**.5))
            # best mixture: lever fraction f, t=f*meas+(1-f)*chord
            F=np.linspace(-.5,1.5,41); l=np.array([LL(q,a,f*q.tl2+(1-f)*q.cl2,0,25).sum() for f in F]); ok=F[l>l.max()-.5]; print(a,nm,len(q),'lnL(measured)-lnL(chord) by wall error [mm]',o,'| share of measured slope %.2f [%.2f,%.2f]'%(F[l.argmax()],ok.min(),ok.max()))
    print('all arms: share of the measured slope in the wall position'); 
    for nm,k in (('good',s.good),('mid',~s.good&~s.off),('off',s.off),('off side view',s.ru2.abs()>.2)):
        for sig in (15,25,35):
            F=np.linspace(-.5,1.5,81); l=sum(np.array([LL(q,a,f*q.tl2+(1-f)*q.cl2,0,sig).sum() for f in F]) for a in 'ACD' for q in [s[k&(s.arm2==a)&s.g2.notna()]]); ok=F[l>l.max()-.5]; print('  ',nm,sig,'%.2f [%.2f,%.2f]'%(F[l.argmax()],ok.min(),ok.max()),'lnL at 1 minus at 0: %.1f'%(l[np.abs(F-1).argmin()]-l[np.abs(F).argmin()]),'max %.1f'%l.max())
    print('T1 positions, KS off against good'); 
    for a in 'ACD':
        x,y=s[s.off&(s.arm2==a)],s[s.good&(s.arm2==a)]; print(a,len(x),len(y),'side p %.2f height p %.2f'%(ks_2samp(x.cl2,y.cl2).pvalue,ks_2samp(x.ch2,y.ch2).pvalue),'corr slope-position off: side %.2f height %.2f'%(np.corrcoef(x.tl2,x.cl2)[0,1],np.corrcoef(x.th2,x.ch2)[0,1]))
    x=s[s.off]; print('residual scatter off: side rms %.2f, height rms %.2f; mean side by position third'%(x.ru2.std(),x.rh2.std()),x.groupby([pd.qcut(x.cl2,3)],observed=True).ru2.mean().round(2).tolist(),'height',x.groupby([pd.qcut(x.ch2,3)],observed=True).rh2.mean().round(2).tolist())
    print('off views: side only',((x.ru2.abs()>.2)&(x.rh2.abs()<.1)).sum(),'height only',((x.rh2.abs()>.2)&(x.ru2.abs()<.1)).sum(),'both > .1',((x.rh2.abs()>.1)&(x.ru2.abs()>.1)).sum(),'both>.2',((x.rh2.abs()>.2)&(x.ru2.abs()>.2)).sum())
    print('T3 off share by halves')
    for c in ('q_rel2','q_total2','ms','x_n_strips2','y_n_strips2','drift_len_mm2','mv2','ch2','ntr2','dl','x_split_child2','y_split_child2','x_rescued2','n_cand_x2','n_cand_y2','x_tan_err2','y_tan_err2','x_cens_frac2','y_cens_frac2','chi2dof_x2','xy_time_ok2','xy_balance_ok2','censored_window2','x_n_flagged2','x_t0_err2'):
        v=s[c].astype(float); b=(v>s.groupby('arm2')[c].transform(lambda z:z.astype(float).median())); t=pd.crosstab(b,s.off); 
        if t.shape==(2,2): print('  %-18s low %d/%d=%.2f high %d/%d=%.2f p %.3f'%(c,t.iloc[0,1],t.iloc[0].sum(),t.iloc[0,1]/t.iloc[0].sum(),t.iloc[1,1],t.iloc[1].sum(),t.iloc[1,1]/t.iloc[1].sum(),chi2_contingency(t)[1]))
    s.to_parquet('s.parquet')
