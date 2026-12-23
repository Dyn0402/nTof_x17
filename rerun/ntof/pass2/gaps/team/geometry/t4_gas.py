"""g_D from durations alone: series gas A->B->C->D, Magboltz 90/10, water per period from T_A, T_C."""
import sys; sys.argv=['x']; exec(open('/media/ucla/work/ntof_pass2/gaps/team/field/gas.py').read().split("for nm,v,gs")[0])
from bdlib import *; import gap_lines as GL
from scipy.optimize import least_squares
vt=pd.read_parquet(W_:=Path('/media/ucla/work')/'ntof_pass1/vt/vt_smooth.parquet') if False else pd.read_parquet('/media/ucla/work/ntof_pass1/vt/vt_smooth.parquet'); vt=vt[vt.trigger=='cosmic']
c=HERE/'t4_T.csv'
if not c.exists():
    rows=[]; rng=np.random.default_rng(0)
    # periods: bins of the smoothed v_C (water), so that every bin has one gas
    vc=vt[vt.arm=='C'].set_index(['run','subrun','tag']).v_fit; edges=np.quantile(vc,np.linspace(0,1,9)); edges[-1]+=1
    for arm in 'ACD':
        cal=GL.Cal(arm); S={(b,p):[] for b in range(8) for p in 'xy'}
        for i,r in enumerate(vt[vt.arm==arm].itertuples()):
            k=(r.run,r.subrun,r.tag)
            if k not in vc.index or (arm!='D' and i%4): continue
            z=np.load(f'/media/ucla/work/ntof_pass1/vt_npz/run_{r.run}/{r.subrun}/vt_run_{r.run}_{r.subrun}_{r.tag}_{arm}.npz') if Path(f'/media/ucla/work/ntof_pass1/vt_npz/run_{r.run}/{r.subrun}/vt_run_{r.run}_{r.subrun}_{r.tag}_{arm}.npz').exists() else None
            if z is None or not len(z['eid']): continue
            b=np.searchsorted(edges,vc[k],'right')-1
            for p in 'xy': m=good({f'{p}_{q}':pd.Series(z[f'{p}_{q}']) for q in ('sat','nsig','ncl')},p).to_numpy(); S[b,p].append(z[f'{p}_S'][m].astype(float))
        for (b,p),s in S.items():
            s=np.concatenate(s); T=cal.T(s); e=np.std([cal.T(s[rng.integers(0,len(s),len(s))]) for _ in range(15)]); rows.append(dict(arm=arm,bin=b,view=p,n=len(s),T=T,e=e))
    pd.DataFrame(rows).to_csv(c,index=False)
T=pd.read_csv(c); G1=T.assign(w=1/T.e**2).groupby(['arm','bin']).apply(lambda q:pd.Series(dict(T=q['T'].mean(),e=np.sqrt((q.e**2).sum())/2+1.5))).unstack(0); print(G1.round(1))
rat={'A':.964,'C':.976,'D':.977}; TT={a:G1['T'][a].to_numpy()/rat[a] for a in 'ACD'}; eT={a:G1['e'][a].to_numpy() for a in 'ACD'}
def vel(w,g): return G(np.c_[np.clip(w,0,1.5),np.full(len(w),7000/g)])
def water(T,g): return np.array([ws[np.argmin(abs(g/G(np.c_[ws,np.full(len(ws),7000/g)])*1e3-t))] for t in T])
for gA,gC in ((28.0,28.6),(28.7,28.6),(28.0,29.4),(28.0,28.0)):
    wA,wC=water(TT['A'],gA),water(TT['C'],gC)
    print(f'gA {gA} gC {gC} wA',wA.round(3),'wC',wC.round(3)); D=TT['D']; e=np.hypot(eT['D'],eT['C'])
    for lab,mod in (('r=1',1.),('r=0',0.),('r free',None)):
        f=lambda q:(q[0]/vel(wC+(q[1] if mod is None else mod)*(wC-wA)/2,q[0])*1e3-D)/e
        s=least_squares(f,[27.,.5],x_scale=[1,.1]) if mod is None else least_squares(lambda q:f([q[0],0]),[27.]); 
        cov=np.linalg.pinv(s.jac.T@s.jac); print('  ',lab,'g_D %.2f +- %.2f'%(s.x[0],cov[0,0]**.5),('r %.2f +- %.2f'%(s.x[1],cov[1,1]**.5) if mod is None else ''),'chi2 %.1f/%d'%(2*s.cost,len(D)-len(s.x)))
    for g in (26.1,29.6):
        s=least_squares(lambda q:(g/vel(wC+q[0]*(wC-wA)/2,g)*1e3-D)/e,[.5]); print('   g fixed',g,'r %.2f'%s.x[0],'chi2 %.1f/%d'%(2*s.cost,len(D)-1),'pulls',s.fun.round(1))
