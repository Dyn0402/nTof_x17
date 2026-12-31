"""Geant4 counterpart of trk.py: walls (>12 mV) and tracks in the second chamber per decay from r2 (turned) and u2 (as born), triggers per decay from the full decays; efficiencies and REL of nb4"""
import sys,os,glob,numpy as np,pandas as pd; HOME=os.getcwd(); N6='/media/ucla/work/ntof_pass2/holistic6/neigh'; sys.path.insert(0,N6); os.chdir(N6); sys.argv=['x','spec']; import nb4 as M; from nb4 import *
CAP=S.CAP; AX=S.AX; Lt=np.array(list('DBAC')); EFF=dict(A=.91,B=.13,C=.79,D=.57); src=open(P2+'/simlib.py').read().replace("(t.tu.abs()<.5)&(t.tv.abs()<.5)","(t.tu.abs()<.75)&(t.tv.abs()<.75)"); ns={}; os.chdir(P2); exec(src,ns); rd=ns['read']; os.chdir(HOME)
def meas(x,rng):
    a=x.arm.to_numpy(); P=x[['gx','gy','gz']].to_numpy(float); v=x[['px','py','pz']].to_numpy(float); e=x.ke.to_numpy(float); z=a>=2; n=np.where(z,v[:,2],v[:,0]); T=np.stack([np.where(z,v[:,0],v[:,2])/n,v[:,1]/n],1); g=.08*(e+.511)/(e*(e+1.022)); E=np.zeros_like(T)
    for i in range(4): m=a==i; E[m]=S.err(T[m],Lt[i],rng,'cos',0.)
    T=T+E+rng.standard_t(5,size=T.shape)/1.12*g[:,None]*(1+T**2); ok=np.abs(T).max(1)<.5; D=np.stack([np.where(z,T[:,0],1.),T[:,1],np.where(z,1.,T[:,0])],1); D/=np.linalg.norm(D,axis=1)[:,None]; n=np.cross(D,AX); n/=np.linalg.norm(n,axis=1)[:,None]; return np.abs(((P-CAP)*n).sum(1)),ok
def rel1(d,y):
    if y=='B': return np.ones(len(d))
    z=d.rename(columns={c:c+'2' for c in ('gx','gy','gz','tu','w_lo','ke','arm')}); return rel(z,y)
def prep(bases,seed=4,turn=False):
    d,N=rd(bases); k=d.trk.to_numpy(); d['c']=np.nan; d['ok']=False; c,ok=meas(d[k],np.random.default_rng(seed)); d.loc[k,'c']=c; d.loc[k,'ok']=ok; d['eff']=0.
    for i in range(4): m=k&(d.arm==i).to_numpy(); d.loc[m,'eff']=rel1(d[m],Lt[i])*EFF[Lt[i]]
    return d,N
X=[X3+x for x in ('B2_1','pubd_1','meas_1','meas_2','drawn_1','drawn_2','A2_1')]
_t=pd.concat([pd.read_parquet(f'../../holistic9/refpair9/wn_{i}.parquet') for i in range(4)]); _t=_t[_t.y1.notna()]; NT={(a,h):((_t.arm1==a)&(_t.c<h)).sum() for a in 'ABCD' for h in (20,1e9)}
if __name__=='__main__':
    f,Nf=prep(X); T=pd.read_csv('trk_data.csv'); print('full decays',Nf)
    ntr={(a,h):((f.arm==list('DBAC').index(a))&f.tr&f.ok&(f.c<h)).sum()/Nf for a in 'ABCD' for h in (20,1e9)}
    for nm,b in (('turned',sorted(x[:-6] for x in glob.glob(N6+'/sim/r2_*_n.txt'))),('as born',sorted(x[:-6] for x in glob.glob(N6+'/sim/u2_*_n.txt')))):
        d,N=prep(b); 
        for lab,h in (('<20',20),('all',1e9)):
            x=d[d.tr&d.ok&(d.c<h)][['id','arm']].merge(d[d.wall][['id','arm','ok','eff','tr','ke']],on='id',suffixes=('1','2')); x=x[(x.arm1!=x.arm2)&~(x.arm1+x.arm2).isin([1,5])]; x['L1'],x['L2']=Lt[x.arm1],Lt[x.arm2]
            for a in 'ABCD':
                u,v=('B','D') if a in 'AC' else ('A','C'); q=x[x.L2==a]; r=T[(T.trig==lab)&(T.arm2==a)].iloc[0]; tt=pd.concat([pd.read_parquet(R) for R in []]) if 0 else None
                W=0;K=0;E2=0
                for o in (u,v): m=q[q.L1==o]; n1=NT[(o,h)]; f1=n1/(ntr[(o,h)] if nm=='turned' and 0 else ntr[(o,h)])/N*1.; W+=len(m)*f1; K+=(m.ok*m.eff).sum()*f1; E2+=len(m)*f1**2
                print(nm,lab,a,'walls data %.0f+-%.0f Geant4 %.0f+-%.0f ratio %.2f+-%.2f | tracks data %d Geant4 %.1f ratio %.2f+-%.2f | track per wall data %.3f+-%.3f Geant4 %.3f'%(r.walls,r.ew,W,E2**.5,r.walls/W,np.hypot(r.ew/r.walls,E2**.5/W)*r.walls/W,r.tracks,K,r.tracks/K,r.tracks**.5/K,r['share'],r.es,K/W))
