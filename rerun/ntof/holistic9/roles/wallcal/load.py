"""lean per-arm table for the bar calibration. usage: load.py A"""
import sys,glob,numpy as np,pandas as pd,os
from ntof_scint_stack import ana
S=dict(B='/media/ucla/work/ntof_arm_b/scint/').get(sys.argv[1],'/media/ucla/work/ntof_pass2/ana_r5/scint_stack/'); a=sys.argv[1]
g=pd.read_csv(S+'geometry.csv'); g=g[g.arm==a].iloc[0]; F=pd.read_parquet(S+f'ana/pointing_{a}.parquet'); F=F[(F.variant=='used')&(F.fit_pass==2)]
fw=F[(F.layer=='wall')&(F.axis=='u')].iloc[0]; al,lam,off=fw.alpha,fw.lam,float(np.ravel(eval(fw.offset) if isinstance(fw.offset,str) else fw.offset)[0])
uc,vc=ana.CAPSULE_UV[a]; C=['run','arm','n_trk','event_id','u_mm','v_mm','tan_raw_x','tan_v_raw','k_arm','t_since_flash_ns','p1_amp_on','p2_amp_on','other_hw','chi2dof_y','q_per_len']+[f'w{i}_{q}_{w}' for i in range(1,9) for q in('amp','dt','sat') for w in ('on','off') if not(w=='off' and q!='amp')]
out=[]
for f in sorted(glob.glob(S+'tracks/*.parquet')):
    d=pd.read_parquet(f,columns=C,filters=[('arm','==',a)]); d=d[d.n_trk==1]
    if not len(d): continue
    k=d.k_arm.fillna(1.).to_numpy(float); m=k*d.tan_raw_x.to_numpy(float); u=d.u_mm.to_numpy(float); uw=u+g.L_wall*(al*(u-uc)/g.w_strip+lam*m)-off; ty=k*d.tan_v_raw.to_numpy(float)
    q=np.floor((uw+225)/25); grp=np.floor((uw+225)/100).astype(int); ok=(grp>=0)&(grp<4)&np.isfinite(ty)
    o=pd.DataFrame(dict(run=d.run.astype(str).str[4:].astype(int).to_numpy(),ev=d.event_id.to_numpy(),ms=d.t_since_flash_ns.to_numpy()/1e6,uw=uw,tx=al*(u-uc)/g.w_strip+lam*m,v=d.v_mm.to_numpy(float),ty=ty,plas=(d.p1_amp_on.notna()|d.p2_amp_on.notna()).to_numpy(),oth=d.other_hw.to_numpy(bool)))
    for n in ('a1','a2','t1','t2','sat','nlit','noff'): o[n]=np.nan
    A=np.stack([d[f'w{i}_amp_on'].to_numpy(float) for i in range(1,9)],1);T=np.stack([d[f'w{i}_dt_on'].to_numpy(float) for i in range(1,9)],1);Z=np.nan_to_num(np.stack([d[f'w{i}_sat_on'].to_numpy(float) for i in range(1,9)],1));O=np.stack([d[f'w{i}_amp_off'].to_numpy(float) for i in range(1,9)],1)
    r=np.arange(len(d)); gg=np.clip(grp,0,3)
    o['a1'],o['a2'],o['t1'],o['t2']=A[r,2*gg],A[r,2*gg+1],T[r,2*gg],T[r,2*gg+1]; o['sat']=Z[r,2*gg]+Z[r,2*gg+1]; o['grp']=grp
    P=np.isfinite(A[:,::2])&np.isfinite(A[:,1::2]); o['nlit']=P.sum(1); o['noff']=(np.isfinite(O[:,::2])&np.isfinite(O[:,1::2])).sum(1)
    o['lit']=(P*[1,2,4,8]).sum(1); out.append(o[ok].astype({c:'float32' for c in ('ms','uw','tx','v','ty','a1','a2','t1','t2','sat','nlit','noff')}))
d=pd.concat(out,ignore_index=True); d.to_parquet(f'/media/ucla/work/ntof_pass2/holistic9/wallcal/t_{a}.parquet'); print(a,len(d),'both',np.isfinite(d.a1*d.a2).sum(),'L',g.L_wall,'sig',fw.sigma,sorted(d.run.unique())[:4])
