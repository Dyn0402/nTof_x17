"""sim2.py [TAG] -- tracks of my photon-gun runs (seeds 11-19) and gamma10's five: arm A, C: position on the strips, slopes, smeared as captrk (12B residuals), source region and place; weights per 7e12 protons x reconstruction (.895 A, .842 C) -> simtracks.parquet; table by source"""
import sys,os,glob; ME='/media/ucla/work/ntof_pass2/holistic10/offcap10/'; os.chdir('/media/ucla/work/ntof_pass2/holistic10/gamma10'); sys.path[:0]=[ME,'.']; import numpy as np,pandas as pd,uproot,sim1,src,ana; src.T='/home/dylan/.claude-alexandra/jobs/8c4d8ffe/tmp/offcap10/'
R='/home/dylan/.claude-alexandra/jobs/8c4d8ffe/tmp/offcap10/run/'; REC={2:.895,3:.842}; GAP={2:27.7,3:29.1,0:26.7,1:31.4}
def one(dirs,halo=False,kinds='GSOMEN',weight=1.,seeds=None):
    d,n=sim1.load(dirs,halo,kinds,seeds=seeds); P=src.points2('3he',halo); 
    for c in('name','tag'): d['s'+c]=P[c].to_numpy()[d.pt]
    for c in 'xyz': d['s'+c]=P[c].to_numpy()[d.pt]
    d['w']*=weight; return d,n
def finish(d):
    sys.path.insert(0,'/home/dylan/PycharmProjects/nTof_x17'); from sept26_prelim_analysis import capsule_b12 as B
    G=d.arm.map(GAP); d['um']=d.u+d.tu*G; d['vm']=d.v+d.tv*G; d['wt']=d.w*d.trig; r=np.random.default_rng(7); d['X'],d['Y'],d['TX'],d['TY']=[d[c].astype(float) for c in('um','vm','tu','tv')]
    for i,a in((2,'A'),(3,'C')):
        q=B.resid(a); k=np.flatnonzero(d.arm==i); j=r.integers(0,len(q),len(k)); 
        for c,s in(('X','du'),('Y','dv'),('TX','dtu'),('TY','dtv')): d.loc[d.index[k],c]+=q[s].to_numpy()[j]
    d['cap']=d.sname.str.startswith('He3Cap'); d['px']=d.X-239.6*d.TX; d['py']=d.Y-239.6*d.TY
    med=d[d.cap&((d.px).abs()<60)].groupby('arm').px.median(); d['px']-=d.arm.map(med); d['off']=d.px.abs()>40; d['acc']=(d.X.abs()<200)&(d.Y.abs()<200)
    ang=np.degrees(np.arctan2(d.sz,d.sx)); sa=pd.cut(ang.where(ang>-135,ang+360),[-135,-45,45,135,225],labels=['C','D','A','B']).astype(str); d['sarm']=sa; d['own']=d.sarm==d.arm.map(dict(enumerate('DBAC')))
    near=np.sqrt(d.sx**2+d.sz**2)<340; nc=d.sname.str.contains('GasFrame|WindowFlange|SupportPlate|PCB|Drift|Mesh|Micromesh|Kapton|Mylar|AmpGas|Window'); d['grp']=np.select([d.cap,d.reg==0,nc&d.own,nc,d.reg==5,d.sname=='World',(d.reg==6),(d.sy<-250),(np.sqrt(d.sx**2+d.sy**2+d.sz**2)<1300)],['capsule','target holder','own chamber','other chambers','posts, frames','air','pipe, floor','below, near','around, < 1.3 m'],'hall, > 1.3 m'); return d
def combine(d):
    # the runs sampled over everything, gamma10's seven (simtest.parquet, their files are gone) and the runs sampled near the set-up measure the same thing: for the near objects outside the capsule the weights are 1/2 : 1/7.. by effective tracks
    old=pd.read_parquet(ME+'simtest.parquet').assign(set='gamma10'); D=lambda q:np.sqrt(q.sx**2+q.sy**2+q.sz**2); d=pd.concat([d,old],ignore_index=True); near=(D(d)<1300)&~d.cap&(d.reg>0); neff=lambda s,m:(lambda k:k.wt.sum()**2/max((k.wt**2).sum(),1e-30))(d[(d.set==s)&m&(d.trig>0)]) if ((d.set==s)&m).any() else 0.
    for m,S in((near,('all','gamma10','near')),(~near,('all','gamma10'))):
        n={s:neff(s,m&(d.arm>1)) for s in S}; t=sum(n.values()); print('near' if S[-1]=='near' else 'far + capsule','effective tracks',{k:round(v) for k,v in n.items()},'yields',{s:round(d.wt[(d.set==s)&m&(d.arm>1)&(d.px.abs()>40)&d.t.between(3,16)].sum(),2) for s in S})
        for s in S: d.loc[(d.set==s)&m,'wt']*=n[s]/t
    return d
f=lambda g:g.agg(w=('wt','sum'),e=('wt',lambda v:(v**2).sum()**.5),n=('trig','sum'))
if __name__=='__main__':
    L=[]; 
    for nm,h,sd in(('all',False,(11,14)),('near',False,(21,29)),('halo',True,(50,59))):
        try: a,n=one([R],h,seeds=sd)
        except ValueError: print(nm,'no runs'); continue
        L.append(a.assign(set=nm)); print(nm,n,'runs',len(a),'tracks')
    d=finish(pd.concat(L,ignore_index=True)); d=d[d.acc&(d.trig>0)]; d['wt']*=d.arm.map(REC).fillna(.87); d=combine(d); d.to_parquet(ME+'simtracks.parquet'); k=d[d.t.between(3,16)]
    print(f(k.groupby(['off','arm'])).unstack().round(3).to_string()); print(f(k.groupby(['off','s','f']))); print(f(k[k.arm>1].groupby(['arm','off','grp'])).round(3).to_string()); o=k[k.off&(k.arm>1)]; print(f(o.groupby('sname')).sort_values('w',ascending=False).head(40).round(3).to_string()); print(f(o.groupby('Zs')).sort_values('w',ascending=False).head(14).round(3).to_string())
