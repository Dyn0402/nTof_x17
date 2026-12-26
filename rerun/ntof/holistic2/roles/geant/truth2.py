"""truth2.py <normal|heavy> -- all tracked own-arm triggers of A and C in the 12B samples: stratum (order pair, xray, near, lone as in b12/select_b12.py, same edges and seeds), for pairs the true separation at the mesh and the volume where the second electron is born, weights for the beam places (PIPE AXIS from the capsule axis) -> dig/truth_{normal,heavy}.parquet"""
import sys,os,glob,numpy as np,pandas as pd; from concurrent.futures import ProcessPoolExecutor
S='/media/ucla/work/ntof_pass2/holistic2/geant/'; sys.path[:0]=[S+'b12','/media/ucla/work/ntof_pass2/holistic2/escale']; import scint_cal as SC,beamweight as BW
PL={'10.9_7':(10.9,7.),'10_4.5':(10.,4.5),'12_6':(12.,6.)}; K=['event','arm']
def grp(v): return np.select([v=='He3Cap_CFRP',v.str.startswith('He3'),v=='World'],['wrap','capsule Al, gas','air'],'chamber')
def one(a):
    j,f=a; b=f[:-13]; n=int(open(b+'_skim.csv').read().split()[1].split(',')[0]); a=pd.read_parquet(f); a=pd.concat([d[SC.triggers(d[['pL','pR']].to_numpy(float),d[['g0','g1','g2','g3']].to_numpy(float),'DBAC'[i],np.random.default_rng([1226,j,i]))[0]] for i,d in a.groupby('arm')]); a=a[a.arm>=2][K]
    t=pd.read_parquet(b+'_tracks.parquet',columns=K+['u','v','w','tu','tv','full','ke','op','ov','px','py','pz','ox','oy','oz']); t=t[t.full&(t.arm>=2)].merge(a,on=K); t['ins']=(t.tu.abs()<.5)&(t.tv.abs()<.5); g=t.groupby(K).agg(n=('ins','size'),k=('ins','sum')).reset_index(); e=g[g.k>=1].copy()
    x=pd.read_parquet(b+'_xray.parquet'); m=pd.MultiIndex.from_frame(e[K]).isin(pd.MultiIndex.from_frame(x[K])); e['kind']=np.select([e.k>=2,m,e.n>=2],['pair','xray','near'],'lone'); e['xr']=m
    p=t[t.ins].merge(e.loc[e.kind=='pair',K],on=K); p['um']=p.u+p.tu*(35.1-p.w); p['vm']=p.v+p.tv*(35.1-p.w); p['beta']=p.op=='Radioactivation'; p=p.sort_values(['beta','ke'],ascending=False); q=p.drop_duplicates(K); r=p[p.duplicated(K)].drop_duplicates(K); z=q.merge(r,on=K,suffixes=('1','2')); z['s']=np.maximum(abs(z.um1-z.um2),abs(z.vm1-z.vm2)); z['born']=grp(z.ov2.astype(str)); z['op2_']=z.op2.astype(str); z=z.rename(columns=dict(ke2='ke_2',ke1='ke_1')); z['cosang']=((z.px1*z.px2+z.py1*z.py2+z.pz1*z.pz2)/np.sqrt((z.px1**2+z.py1**2+z.pz1**2)*(z.px2**2+z.py2**2+z.pz2**2)))
    e=e.merge(z[K+['s','born','op2_','ke_1','ke_2','cosang','ox2','oy2','oz2']],on=K,how='left').merge(pd.read_parquet(b+'_events.parquet',columns=['event','x','y','z']),on='event').assign(job=j,tag=os.path.basename(b)); return n,os.path.basename(b),e
if __name__=='__main__':
    v=sys.argv[1]; F=sorted(glob.glob(S+f"sim/{dict(normal='prod',heavy='heavy')[v]}/*_arms.parquet"))
    with ProcessPoolExecutor(4) as X: R=list(X.map(one,enumerate(F)))
    NG={}; 
    for n,b,e in R: g=(6.,0.) if b.startswith('f') else (10.,4.5); NG[g]=NG.get(g,0)+n
    e=pd.concat([r[2] for r in R],ignore_index=True); N=sum(NG.values()); d=lambda p:BW.P(e.x-BW.CAP[0]-p[0],e.z-BW.CAP[1]-p[1]); q=sum(n*d(p) for p,n in NG.items())/N
    for k,p in PL.items(): e['w_'+k]=np.where(q>0,d(p)/np.where(q>0,q,1),0)
    e.to_parquet(S+f'dig/truth_{v}.parquet',index=False); print(v,'decays',NG,'files',len(F))
    for a,i in (('A',2),('C',3)):
        t=e[e.arm==i]; print(a,'tracked',len(t),t.kind.value_counts().to_dict())
        for k in PL: w=t['w_'+k]; o={s:100*w[t.kind==s].sum()/w.sum() for s in ('pair','near','xray')}; er=100*np.sqrt((w[t.kind=='pair']**2).sum())/w.sum(); print('   ',k,'pair %.3f +- %.3f %%  near %.2f xray %.2f'%(o['pair'],er,o['near'],o['xray']),'eff.stat %.2f'%(w.sum()**2/(w**2).sum()/len(w)))
