"""direct.py -- check of the reweighting: true second-electron fraction of tracked own-arm triggers from geant's b12test, simulated directly at pose (10,4.5), same definition (q3.strata) -> direct.csv"""
import sys; sys.path[:0]=['/media/ucla/work/ntof_pass2/holistic/pairs/r2']; import q3; from q3 import *; G_='/media/ucla/work/ntof_pass2/holistic2/geant/'; BE=np.array([0,24,40,60,80,120,180,400.]); out=[]
for nm,ft in (('b12test (10,4.5)',sorted(glob.glob(G_+'sim/b12test/kt_*_tracks.parquet'))),('caps table (6,0)',[G_+'tables/tracks_caps.parquet'])):
    L=[]
    for f in ft:
        a=pd.read_parquet(f.replace('tracks','arms'),columns=['event','arm','wall_max','plas_max']); t=pd.read_parquet(f,columns=['event','arm','u','v','w','tu','tv','full','own_p','ov','op']); t=t[t.full&t.arm.isin([2,3])].merge(a[(a.plas_max>1.5)&(a.wall_max>.2)],on=['event','arm']); t['file']=f.split('/')[-1]; L.append(t)
    q=pd.concat(L,ignore_index=True); q['um']=q.u+q.tu*(35.1-q.w); q['vm']=q.v+q.tv*(35.1-q.w); q['ins']=(q.tu.abs()<.5)&(q.tv.abs()<.5); q['up']=q.um+q.tu*(413-239.6); q['uw']=q.um+q.tu*(331-239.6); q['plas_eV']=q.own_p; q['plas_bar_eV']=q.plas_max*1e6; q['wall_bar_eV']=q.wall_max*1e6; print(nm,'duplicate event keys',a.duplicated(['event','arm']).sum(),'median tu by arm',q.groupby('arm').tu.median().round(3).to_dict())
    for ch in 'AC': f=strata(q[q.arm==A4[ch]],ch); n=len(f); k=(f.kind=='pair').sum(); r=(f.kind=='near').sum(); out.append(dict(sample=nm,arm=ch,tracked=n,pairs=k,pair_pct=100*k/n,err=100*k**.5/n,near_pct=100*r/n))
X=pd.DataFrame(out); print(X.round(3).to_string()); X.to_csv('/media/ucla/work/ntof_pass2/holistic2/csecond/direct.csv',index=False)
for s,g in X.groupby('sample'): v=g.set_index('arm').pair_pct; e=(g.err/g.pair_pct); print(s,'C/A %.3f ± %.3f'%(v.C/v.A,v.C/v.A*np.hypot(*e)))
