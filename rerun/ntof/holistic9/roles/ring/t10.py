import w10; from w10 import *
P2='/media/ucla/work/ntof_pass2/holistic4/pairs2'; os.chdir(P2); sys.path.insert(0,P2); import simlib as S; import glob
X='/media/ucla/work/ntof_pass2/holistic3/xs/nosheet/sim/'; bs=[X+x for x in ('B2_1','pubd_1','meas_1','meas_2','drawn_1','drawn_2','A2_1')]+S.runs('b12_*')+sorted(f[:-6] for f in glob.glob('/media/ucla/work/ntof_pass2/holistic6/neigh/sim/n12_*_n.txt'))
d,N=S.read(bs); E=pd.concat([pd.read_parquet(b+'_events.parquet',columns=['event','x','y','z']).assign(id=lambda e,i=i:i*10**8+e.event) for i,b in enumerate(bs)]).drop(columns='event'); d=d.merge(E,on='id'); print('events table rows',len(E),'of',N)
v=pd.read_csv('/media/ucla/work/ntof_pass2/holistic3/xs/new/v_B2.csv'); vw=wt(v.x_mm.to_numpy(),v.z_mm.to_numpy()); mn=np.minimum(vw,8).mean(); B=np.arange(-180,181,30); az=lambda x,z:np.degrees(np.arctan2(z+9.51,x+14.78)); h=np.histogram(az(v.x_mm,v.z_mm),B)[0]/len(v)
d['w_new']=np.minimum(wt(d.x.to_numpy(),d.z.to_numpy()),8)/mn; d['w_old']=1.; d['w_uni']=(1/12/h)[np.clip(np.digitize(az(d.x,d.z),B)-1,0,11)]; os.chdir(HOME); d.to_parquet('full.parquet')
Lt=np.array(list('DBAC')); D=pd.read_csv('../refpair9/walls2.csv')
import inspect
x=d[d.tr&d.trk].reset_index(drop=True)
src=open('../refpair9/w2.py').read(); i=src.index('CAP=np'); ns=dict(np=np,pd=pd,S=S,Lt=Lt); exec(src[i:src.index('t=pd.concat')],ns); j_=src.index('def meas'); exec(src[j_:src.index('def sim(b)')],ns)
x['c'],ok=ns['meas'](x,np.random.default_rng(4)); x=x[ok]; x['L']=Lt[x.arm]
j=x[['id','arm','c','w_new','w_old','w_uni']].merge(d[d.wall][['id','arm','trk','ke']],on='id',suffixes=('1','2')); j=j[(j.arm1!=j.arm2)&~(j.arm1+j.arm2).isin([1,5])]; j['lab']=[Lt[a]+'>'+Lt[b] for a,b in zip(j.arm1,j.arm2)]
print('triggers per 1000 decays by arm',{k:{a:round(1e3*x[k][(x.L==a)&(x.id<7*10**8)].sum()/2.1e6,2) for a in 'ABCD'} for k in ('w_uni','w_old','w_new')})
for lo,hi in ((0,20),(0,1e9)):
    R=[]
    for l in sorted(j.lab.unique()):
        z=D[(D.lab==l)&(D.lo==lo)&((D.hi==hi)|((hi>1e8)&(D.hi>1e8)))].iloc[0]; o=dict(lab=l,data=z.on-z.off,cnt=z.nt*z.cnt); xx=x[(x.L==l[0])&(x.c<hi)&(x.id<7*10**8)]; q=j[(j.lab==l)&(j.c<hi)]
        for k in ('w_uni','w_old','w_new'): o[k]=z.nt*(q[k].sum()/3.9)/(xx[k].sum()/2.1); o['e'+k[1:]]=o[k]*(q[k]**2).sum()**.5/q[k].sum()
        R.append(o)
    R=pd.DataFrame(R); print(lo,hi); print(R.round(1).to_string()); R['sec']=R.lab.str[2]
    g=R.groupby('sec')[['data','cnt','w_uni','w_old','w_new']].sum(); e=R.assign(**{c:R[c]**2 for c in ('e_uni','e_old','e_new')}).groupby('sec')[['e_uni','e_old','e_new']].sum()**.5; 
    print(pd.concat([g,e,pd.DataFrame({k+'_r':g.data/(g[k]+g['cnt']) for k in ('w_uni','w_old','w_new')})],axis=1).round(2).to_string()); t=g.sum(); print('total',{k:round(t.data/(t[k]+t['cnt']),2) for k in ('w_uni','w_old','w_new')})
