"""rings of the neighbour pairs with the second track refitted: t0 free (n), own closure (f, sigma 15 ns), t0 held at the single-track median with sigma 5 ns (t); and with the capsule slope inserted (the only thing that would remove the surplus)"""
from tab import *; T=pd.read_parquet('tmap.parquet'); rd=lambda pat:pd.concat([pd.read_parquet(f) for f in glob.glob(pat)]).set_index('ix')
w=pd.read_parquet('sec.parquet'); K=['run','event_id','tag','arm2','x_p02','y_p02']; k=lambda d,c:d[c].astype(str).agg('|'.join,axis=1)
E=pd.concat([pd.read_parquet('ev.parquet').query("kind!='single'"),pd.read_parquet('evp.parquet')]); R=pd.concat([rd('rt_*.parquet'),rd('rtp_*.parquet')]); E=E.join(R,how='inner'); E['k']=k(E,['run','event_id','tag','arm','x_p0','y_p0']); E=E.drop_duplicates('k').set_index('k')
z=w[(w.doca<20)&(w.vy.abs()<45)&~w.graz&(w.vax<150)&w.arm2.isin(list('ACD'))].copy(); z['k']=k(z,K); z=z.join(E[[c for c in E if c[:2] in('x_','y_') and c not in w and c not in('x_p0','y_p0')]],on='k',rsuffix='_r'); has=z.x_wf.notna()&z.y_wf.notna(); print('pairs',len(z),'refitted in both views',has.sum())
def rings(z,dl,dh):
    P1,D1,P2,D2=V(z,'p0','1'),V(z,'d','1'),V(z,'p0','2'),V(z,'d','2'); n,l=nl(z.arm2); r=np.arange(len(z)); s=np.sign(P2[r,n]); D2=D2*(s*np.sign(D2[r,n]))[:,None]; t=D2/np.abs(D2[r,n])[:,None]; M=P2-15*t; t[r,l]+=dl; t[:,1]+=dh; D=t/np.linalg.norm(t,axis=1)[:,None]; a,v,y=lines(P1,D1,M,D); ok=(a<20)&(np.abs(y)<45); return [int((ok&(v>=lo)&(v<hi)).sum()) for lo,hi in ((0,20),(20,60),(60,150),(150,1e9))]
q=z[has]; print('  table slopes',rings(q,0*q.tl2,0*q.th2)); O=[('table',*rings(q,0*q.tl2,0*q.th2),0,0)]
A=lambda p:T.loc[[(a,p) for a in q.arm2],'a'].to_numpy()
for v,lab in (('f','same prior, own refit'),('t','t0 at single-track median, 5 ns'),('n','t0 free')):
    dl=np.nan_to_num((q['x_w'+v]-q.x_w2)*A('x')); dh=np.nan_to_num((q['y_w'+v]-q.y_w2)*A('y')); m=np.maximum(np.abs(dl),np.abs(dh)); g=rings(q,dl,dh); O.append((lab,*g,np.median(m),(m>.05).sum())); print('  %-34s'%lab,g,'median |change| %.4f, > .05: %d, > .1: %d'%(np.median(m),(m>.05).sum(),(m>.1).sum()))
g=rings(q,q.cl2-q.tl2,q.ch2-q.th2); O.append(('capsule slope inserted',*g,0,0)); print('  capsule slope inserted',g)
pd.DataFrame(O,columns=['assumption','0-20','20-60','60-150','lost to >150','median_change','n_change_gt_.05']).to_csv('rings_refit.csv',index=False)
E['r']=np.maximum((E.tl-E.cl).abs(),(E.th-E.ch).abs()); E['c']=np.where(E.r>.2,'off',np.where(E.r<.1,'good','mid')); 
for p in 'xy': print(p,E.assign(dt=E[p+'_tf']-E[p+'_pred'],dn=E[p+'_tn']-E[p+'_pred'],rz=E[p+'_rz'],ext=E[p+'_ext'],cd=E[p+'_cf']/E[p+'_dof'],nw=E['nw'+p],z5=E[p+'_rz']>5).groupby('c')[['dt','dn','rz','ext','cd','nw','z5']].agg({'dt':'median','dn':'median','rz':'median','ext':'median','cd':'median','nw':'mean','z5':'mean'}).round(2).join(E.groupby('c').size().rename('n')).to_string())
