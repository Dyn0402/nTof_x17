import glob,json,numpy as np,pandas as pd
K={'A':(38.55,42.87),'C':(71.22,68.25)}; W=dict(A=92.77,C=129.62); O=[]
for f in sorted(glob.glob('/media/ucla/work/ntof_pass2/ana/scint_stack/tracks/stack_run_*.parquet')):
    t=pd.read_parquet(f,columns=['run','arm','t_since_flash_ns','hw_A','hw_C','n_trk','dca_axis_mm','l_amp_on','l_area_on','l_sat_on','l_amp_off','p1_amp_on','p2_amp_on','q_total','u_mm','v_mm']+[f'w{i}_amp_on' for i in range(1,9)])
    t=t[t.arm.isin(['A','C'])&(t.n_trk==1)]; t['arm']=t.arm.astype(str); t=t[np.where(t.arm=='A',t.hw_A,t.hw_C).astype(bool)]
    t['P']=np.fmax(t.p1_amp_on.fillna(0)/t.arm.map(lambda a:K[a][0]),t.p2_amp_on.fillna(0)/t.arm.map(lambda a:K[a][1])); O.append(t[['run','arm','t_since_flash_ns','l_amp_on','l_area_on','l_sat_on','l_amp_off','P','dca_axis_mm','u_mm']])
T=pd.concat(O); T['ms']=T.t_since_flash_ns/1e6; T.to_parquet('stack_single.parquet')
E=[2,4,6,8,10,12,15,20,25,30,40,50,60,76]
for a in 'AC':
    d=T[T.arm==a]; ref=d.l_amp_on[d.ms>40].quantile([.5,.9,.99]).to_numpy(); print(a,'LS amp quantiles >40ms',ref)
    for lo,hi in zip(E[:-1],E[1:]):
        q=d[(d.ms>=lo)&(d.ms<hi)&(d.P>3)]; l=q.l_amp_on.notna(); n=len(q)
        print(f'{a} {lo:2d}-{hi:2d} ms n {n:6d} LS fires {l.mean():.4f}+-{(l.sum())**.5/n:.4f} off {q.l_amp_off.notna().mean():.4f} | LS amp q50/90/99 {np.round(q.l_amp_on.quantile([.5,.9,.99]).to_numpy(),1)} | P>5 {(q.P>5).mean():.3f} >7 {(q.P>7).mean():.4f} med {q.P.median():.3f}')
