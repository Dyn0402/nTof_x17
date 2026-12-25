from lib import *; from a5 import *; import a5
pd.set_option('display.width',250)
B['qm']=np.minimum(B.q_total1,B.q_total2); B['dx']=abs(B.x_local1-B.x_local2); B['dy']=abs(B.y_local1-B.y_local2)
for a in 'AC':
    b=B[(B.arm==a)&(B.ms>=25)].copy(); f2=b.q_total2<b.q_total1
    for v in ('x_local','y_local','t0','q_total','dca_source_mm','x_n_strips','y_n_strips','chi2dof_x','chi2dof_y','dtc_ns','x_q_u50','y_q_u50','x_n_sig5','y_n_sig5','x_split_child','y_split_child','x_rescued','y_rescued','x_slope_reliable','y_slope_reliable','xy_time_ok','xy_balance_ok','x_ftst','track_id','low_charge','amp_norm','tanx','tany','pred_sipm_bar','pred_plastic','pred_sipm_s_mm'):
        b[v+'F']=np.where(f2,b[v+'2'],b[v+'1']); b[v+'B']=np.where(f2,b[v+'1'],b[v+'2'])
    b.to_parquet(f'cache/late_{a}.parquet'); F=b[b.qm<2000]; G=b[b.qm>=2000]; q=s[(s.arm==a)&(s.ms>=25)]
    print(a,len(F),len(G)); 
    print(pd.DataFrame({'faint_leg':F[[c+'F' for c in ('t0','q_total','dca_source_mm','x_n_strips','y_n_strips','chi2dof_x','chi2dof_y','dtc_ns','x_n_sig5','y_n_sig5','track_id','amp_norm')]].median().values,'bright_leg':F[[c+'B' for c in ('t0','q_total','dca_source_mm','x_n_strips','y_n_strips','chi2dof_x','chi2dof_y','dtc_ns','x_n_sig5','y_n_sig5','track_id','amp_norm')]].median().values,
      'other pairs small':G[[c+'F' for c in ('t0','q_total','dca_source_mm','x_n_strips','y_n_strips','chi2dof_x','chi2dof_y','dtc_ns','x_n_sig5','y_n_sig5','track_id','amp_norm')]].median().values},index=('t0','q_total','dca_source_mm','x_n_strips','y_n_strips','chi2dof_x','chi2dof_y','dtc_ns','x_n_sig5','y_n_sig5','track_id','amp_norm')).round(2).T.to_string())
    for c in ('x_split_child','y_split_child','x_rescued','y_rescued','x_slope_reliable','y_slope_reliable','xy_time_ok','xy_balance_ok','low_charge'): print(c,round(F[c+'F'].astype(bool).mean(),3),round(F[c+'B'].astype(bool).mean(),3),round(G[c+'F'].astype(bool).mean(),3),round(q[c].mean(),3) if c in q else '')
    m=B.iloc[:0]; dm=np.minimum(b.dx,b.dy); e=[0,2,5,10,20,40,80,400]; print('min(|dx|,|dy|) faint',np.histogram(dm[b.qm<2000],e)[0],'bright',np.histogram(dm[b.qm>=2000],e)[0])
    print('per run faint share of N'); r=b.groupby('run').qm.agg(n='size',f=lambda x:(x<2000).sum()); n=nB[(nB.arm==a)&(nB.ms>=25)].groupby('run').size(); r['N']=n; r['pf']=1e5*r.f/r.N; r['pb']=1e5*(r.n-r.f)/r.N; print(r[r.N>20000].round(0).T.to_string())
    print('x cells',np.histogram(F.x_localF,np.arange(-200,201,25))[0],'singles',(np.histogram(q.x_local,np.arange(-200,201,25))[0]/len(q)*len(F)).round(0)); print('y cells',np.histogram(F.y_localF,np.arange(-200,201,25))[0],(np.histogram(q.y_local,np.arange(-200,201,25))[0]/len(q)*len(F)).round(0))
