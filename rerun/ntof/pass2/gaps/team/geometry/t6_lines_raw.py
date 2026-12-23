"""strip speed of D and B from raw centroids directly against the B-D line slope (run_149), and the B column."""
from t3_raw import *; import warnings; warnings.filterwarnings('ignore'); import gap_lines as GL
if True: L=pd.read_parquet(W/'ntof_pass2/d239/lines/bd_lines.parquet'); L=L[L.run=='run_149']
def load(arm,p):
    o=[]
    for f in sorted(glob.glob(str(HERE/f'raw_run_149_*_{arm}{p}.npz'))):
        z=np.load(f); sub='_'.join(Path(f).stem.split('_')[3:6]); a=pd.DataFrame(dict(tag=z['tag'].astype(str),event_id=z['eid'].astype(int),i=np.arange(len(z['eid'])),ncl=z['ncl'],nsig=z['nsig'],smax=z['smax'],cen=z['cen']))
        a=a.merge(L[L.subrun==sub],on=['tag','event_id']); a['S']=list(z['S'][a.i]); a['M']=list(z['M'][a.i]); o.append(a)
    return pd.concat(o,ignore_index=True)
rng=np.random.default_rng(1); med=GL.med; cal=GL.Cal('D')
for arm in ('DB' if __name__=='__main__' else ''):
    for p,g in (('x','z'),('y','y')):
        Q=load(arm,p); n0=len(Q); ok=(Q.ncl==1)&(Q.nsig>=5)&(Q.smax<3370)&(Q[f'j{g}'].abs()<.5); Q=Q[ok].reset_index(drop=True); S,M=np.stack(Q.S).astype(float),np.stack(Q.M).astype(float); j=Q[f'j{g}'].to_numpy()
        T=cal.T(S); eT=np.std([cal.T(S[rng.integers(0,len(S),len(S))]) for _ in range(30)]); Dh,_=dhat('D',850 if arm=='D' else T); r=[]
        for lo,hi in WIN: s=speed(S,M,Dh,lo,hi); k=np.isfinite(s); s=s*np.sign(np.nansum(s*j)); b=line(j[k],s[k]); r.append('%.2f+-%.2f'%b[:2])
        print(arm,p,'lines',n0,'used',len(Q),'T_box %.0f +- %.0f'%(T,eT),'v_ang(raw) in windows',*r); print('   column',np.round(med(S),2))
        # effective depth of each sample: slope on j of centroid(k) - overall centroid
        c=M/np.where(S>0,S,np.nan); w=np.clip(S,0,None); cb=np.nansum(w*c,1)/w.sum(1); zz=[]
        for k in range(1,18):
            m=np.isfinite(c[:,k])&(S[:,k]>.25*S.max(1)); 
            if m.sum()<40: zz.append('  -  '); continue
            b=line(j[m],(c-cb[:,None])[m,k]); zz.append('%.1f(%.1f)'%b[:2])
        print('   depth(sample) - mean [mm]',*zz)
