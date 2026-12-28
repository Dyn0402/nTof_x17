"""comp.py [block] -- the fixed list: second tracks per 1e5 tracked events, data - randoms - cosmics against the 12B simulation, search block (run//2 even) or confirmation block. -> comp_{block}.csv"""
from lib2 import *; import sys; BL=int(sys.argv[1]) if len(sys.argv)>1 else 0; O=pd.read_csv(S+'norm.csv').set_index(['arm','half']); D=pd.read_parquet(S+'pairs_beam.parquet'); D=D[D.kept]; M=pd.read_parquet(S+'pairs_off.parquet'); M=M[M.kept]; Rn=pd.read_parquet(S+'rand.parquet'); b=pd.read_parquet(S+'trk_beam.parquet'); b=b[b.trig_this_arm.fillna(False).astype(bool)]; Q=pd.concat([pd.read_parquet(S+'sim_pairs.parquet'),pd.read_parquet(S+'simold_pairs.parquet')]); Q.loc[Q.kind=='xray','w']*=.4; rng=np.random.default_rng(2); KE={'A':.83,'C':.74}; out=[]
def gmap(d,med):
    e=np.arange(-212.5,213,25); g=d.groupby([pd.cut(d.x,e,labels=False),pd.cut(d.y,e,labels=False)]).q.agg(['median','size']); g=g[g['size']>20]['median']/med; return lambda x,y:np.nan_to_num(pd.MultiIndex.from_arrays([pd.cut(x,e,labels=False),pd.cut(y,e,labels=False)]).map(g).to_numpy(float),nan=1.)
def add(p,a,sim=False,qs=None):
    p=p.copy(); p['point1']=np.hypot(p.px1,p.py1); p['point2']=np.hypot(p.px2,p.py2); p['xr2']=abs(p.px2); p['same_g']=(p.g1==p.g2)*1.; p['zc']=np.where(p.miss<20,p.z,-9e3); p['r1']=np.hypot(p.x1,p.y1); return p
BN=dict(sep=SB,zc=[-1e4,-8e3,-1000,-150,-60,60,120,180,215,260,400,1e4],miss=[0,3,6,12,20,40,80,400],xr2=[0,10,20,40,80,150,2e3],point1=[0,20,40,60,100,3e3],point2=[0,20,40,80,150,3e3],tm2=[0,.1,.2,.3,.4,.51],dtan=[0,.05,.1,.2,.3,.5,.7,2],same_g=[0,.5,1.5],q2=[0,.5,.7,.85,1.,1.3,9],q1=[0,.85,1.,1.2,1.5,2,99],rq=[0,.25,.4,.55,.7,.85,1.01],y1=[-200,-120,-60,0,60,120,200],x1=[-200,-120,-60,0,60,120,200])
for a in 'AC':
    c0,c1=O.c0[a,'all'],O.c1[a,'all']; g=b[(b.arm==a)&((b.nrun//2)%2==BL)]; one=g[~g.duplicated(['tag','event_id'],keep=False)]; N=len(g.drop_duplicates(['tag','event_id'])); d=D[(D.arm==a)&((D.nrun//2)%2==BL)]; m=M[M.arm==a]; r=Rn[Rn.arm==a]; r=r[(r.nrun//2)%2==BL]; K=200000; u=one.sample(K,random_state=1).rename(columns=dict(x_local='x',y_local='y',tanx='tx',tany='ty',q_total='q'))[['x','y','tx','ty','q']].reset_index(drop=True); v=r.sample(K,replace=True,random_state=2)[['x','y','tx','ty','q']].reset_index(drop=True); k=(np.maximum(abs(u.x-v.x),abs(u.y-v.y))>15).to_numpy(); u,v=u[k].reset_index(drop=True),v[k].reset_index(drop=True); sw=(v.q>u.q).to_numpy()[:,None].repeat(5,1); rp=geo(pd.concat([u.where(~sw,v).add_suffix('1'),v.where(~sw,u).add_suffix('2')],axis=1),c0,c1); s=Q[Q.arm==a]
    med=one.q_total.median(); ls={'A':3424.,'C':3446.}[a]   # median charge of the digitised lone electrons (kind lone_p)
    S_={}; rn=dict(x_local='x',y_local='y',q_total='q'); GM=gmap(one[list(rn)].rename(columns=rn),med); zo=pd.read_parquet(S+'trk_off.parquet',columns=['arm',*rn]); zo=zo[zo.arm==a].rename(columns=rn); GO=gmap(zo,zo.q.median())
    for nm,p,qm in (('d',d,med),('m',m,None),('r',rp,med),('s',s,ls)):
        p=p.copy(); 
        if qm is None: z=pd.read_parquet(S+'trk_off.parquet',columns=['arm','q_total']); qm=z[z.arm==a].q_total.median()
        gm=GM if nm in 'dr' else GO if nm=='m' else (lambda x,y:1.)
        p['gain2']=gm(p.x2,p.y2); p['q1']/=qm*gm(p.x1,p.y1); p['q2']/=qm*p.gain2; p['rq']=p.q2/p.q1; S_[nm]=add(p,a)
    n=O.loc[(a,'all')]; wr=KE[a]*n.rand/len(rp); wm=.005*O.per1e5[a,'off']/len(m); print(a,'N',N,'pairs',len(d),'charge medians data %.0f sim %.0f'%(med,ls))
    for v,be in BN.items():
        be=np.array(be,float); h=np.histogram(S_['d'][v],be)[0]; R_=np.histogram(S_['r'][v],be)[0]*wr; C_=np.histogram(S_['m'][v],be)[0]*wm; m_=np.histogram(S_['s'][v],be,weights=S_['s'].w)[0]; e2=np.histogram(S_['s'][v],be,weights=S_['s'].w**2)[0]; y=h/N*1e5-R_-C_; ey=np.sqrt(np.maximum(h,1)/N**2*1e10+(.1*R_)**2+(.3*C_)**2)
        for i in range(len(h)): out.append(dict(arm=a,var=v,lo=be[i],hi=be[i+1],n=h[i],data=y[i],err=ey[i],rand=R_[i],cosmic=C_[i],sim=m_[i],sim_err=e2[i]**.5,ratio=y[i]/m_[i] if m_[i]>0 else np.nan,diff=y[i]-m_[i],diff_err=np.hypot(ey[i],e2[i]**.5)))
o=pd.DataFrame(out); o.to_csv(S+f'comp_{BL}.csv',index=False); pd.set_option('display.width',250)
for v in BN: z=o[o['var']==v].set_index(['lo','hi','arm'])[['data','err','rand','sim','sim_err','ratio','diff','diff_err']].unstack('arm').swaplevel(axis=1).sort_index(axis=1); print(v); print(z.round(1).to_string(header=(v=='sep')))
