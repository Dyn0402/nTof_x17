"""a5.py -- late (>= 25 ms) pairs, properties of leg 2 (farther from the source) and of the pair: data - accidentals against simulated 12B secondaries (per 1e5 tracked events)."""
from lib import *; import json
from sim_pred import st,T
B=pd.read_parquet('cache/pairs_beam.parquet'); nB=pd.read_parquet('cache/counts_beam.parquet'); s=pd.read_parquet('cache/singles_beam.parquet'); X=pd.read_parquet('cache/sim_tracks.parquet'); NEV={'lone':4000,'pair':2123,'near':1500}
SRC={'A':(-10.9,),'C':(-10.9,)}; ACC={'A':(.494-.448)*1e3,'C':(.458-.397)*1e3}; rng=np.random.default_rng(3)
def simp(a):
    x=X[(X.arm==a)&(X.dist<10)].copy(); x['u']=199.4-x.p0x; x['v']=x.p0y-199.4; x['tu']=x.u-x.tx*239.6; x['tv']=x.v+x.ty*239.6; x['dca']=abs(x.tu-16.1)/np.sqrt(1+x.tx**2)
    den=sum(st[k]/T*x[x.file==k].groupby('eventID').ngroups/NEV[k] for k in st); x['wt']=x.file.map({k:st[k]/T/NEV[k]/den*1e5 for k in st}); x=x.sort_values(['file','eventID','dca']); g=x.groupby(['file','eventID']); n=g.match.transform('nunique'); y=x[n==2]; g=y.groupby(['file','eventID']); p,q=g.nth(0),g.nth(1); 
    return pd.DataFrame(dict(w=p.wt.values,sep=np.maximum(abs(p.u.values-q.u.values),abs(p.v.values-q.v.values)),dca1=p.dca.values,dca2=q.dca.values,tv2=q.tv.values,qr=q.q.values/p.q.values,dt=q.t0.values-p.t0.values,qmin=np.minimum(p.q.values,q.q.values),open=ang(p.tx,p.ty,q.tx,q.ty),chi2=np.maximum(q.chi2x.values,q.chi2y.values),nmin=np.minimum(q.nx.values,q.ny.values),ke2=q.ke.values,ext2=q.ext.values))
def ang(a,b,c,d):
    a,b,c,d=[np.asarray(z,float) for z in (a,b,c,d)]; return np.degrees(np.arccos(np.clip((1+a*c+b*d)/np.sqrt((1+a*a+b*b)*(1+c*c+d*d)),-1,1)))
def dat(b): return pd.DataFrame(dict(sep=b.sep,dca1=b.dca_source_mm1,dca2=b.dca_source_mm2,tv2=b.target_y_mm2,qr=b.q_total2/b.q_total1,dt=b.t02-b.t01,qmin=np.minimum(b.q_total1,b.q_total2),open=ang(b.tanx1,b.tany1,b.tanx2,b.tany2),chi2=np.maximum(b.chi2dof_x2,b.chi2dof_y2),nmin=np.minimum(b.x_n_strips2,b.y_n_strips2)))
def mix(a):
    q=s[(s.arm==a)&(s.ms>=25)].sample(80000,random_state=2,replace=True).reset_index(drop=True); q['t0']=(q.x_t0+q.y_t0)/2; p,r=q.iloc[:40000].reset_index(drop=True),q.iloc[40000:].reset_index(drop=True); num=q.select_dtypes('number').columns; p,r=p[num],r[num]; sw=(p.dca_source_mm>r.dca_source_mm).to_numpy()[:,None]; A=pd.DataFrame(np.where(sw,r,p),columns=num); Bb=pd.DataFrame(np.where(sw,p,r),columns=num); z=A.add_suffix('1').join(Bb.add_suffix('2')); z['sep']=np.maximum(abs(z.x_local1-z.x_local2),abs(z.y_local1-z.y_local2)); return dat(z)
BIN=dict(sep=[0,6,12,24,40,60,80,120,160,400],dca1=[0,10,20,40,80,400],dca2=[0,20,40,60,100,150,400],qr=[0,.25,.5,.75,1,1.5,2,4,100],qmin=[0,1000,2000,4000,8000,16000,1e9],open=[0,5,10,20,30,40,50,90],chi2=[0,2,5,10,30,100,1e9],nmin=[0,4,6,8,12,20,99],dt=[-900,-150,-100,-60,-30,0,30,60,100,150,900],tv2=[-400,-150,-100,-60,-30,0,30,60,100,150,400])
if __name__=='__main__':
    for a in 'AC':
        N=((nB.arm==a)&(nB.ms>=25)).sum(); d=dat(B[(B.arm==a)&(B.ms>=25)]); m=mix(a); y=simp(a); print('=====',a,'data',len(d),'N',N,'sim pairs',len(y),'sum sim %.0f'%y.w.sum())
        for v,e in BIN.items():
            h=np.histogram(d[v],e)[0]; hm=np.histogram(m[v],e)[0]/len(m)*ACC[a]; hs=np.histogram(y[v],e,weights=y.w)[0]; es=np.sqrt(np.histogram(y[v],e,weights=y.w**2)[0]); D=h/N*1e5-hm; print(v); print(pd.DataFrame(dict(lo=e[:-1],data=D,ed=np.sqrt(h)/N*1e5,acc=hm,sim=hs,es=es,diff=D-hs,ed2=np.hypot(np.sqrt(h)/N*1e5,es))).round(1).T.to_string(header=False))
