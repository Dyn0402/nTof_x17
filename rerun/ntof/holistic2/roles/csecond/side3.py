"""side3.py -- near/far dependence of the true second-electron fraction in three samples (posed library (6,0); geant caps (6,0); geant b12test (10,4.5)), about each sample's own capsule axis; then the best estimate at (10,4.5) from all -> side3.csv"""
import sys; sys.path[:0]=['/media/ucla/work/ntof_pass2/holistic/pairs/r2']; import q3; from q3 import *; O='/media/ucla/work/ntof_pass2/holistic2/csecond/'; G_='/media/ucla/work/ntof_pass2/holistic2/geant/'
def loc(p,POSE):
    AX=np.array([POSE[3],1,POSE[4]]); AX/=np.linalg.norm(AX); d=p-np.array(POSE[:3]); s=d@AX; r=d-s[:,None]*AX; return np.degrees(np.arctan2(r[:,2],r[:,0]))%360,np.hypot(r[:,0],r[:,2])
P0=(-12.2,-35,-5.7,-.082,.097); P1=(-15.2,-35,-8.1,-.020,.111); B_=[-1,-.7,-.3,.3,.7,1.001]; K=pd.read_parquet(O+'cache_side.parquet'); S=[('library (6,0)',K[['ch','toward','pair']])]
for nm,ft,PO in (('caps (6,0)',[G_+'tables/tracks_caps.parquet'],P0),('b12test (10,4.5)',sorted(glob.glob(G_+'sim/b12test/kt_*_tracks.parquet')),P1)):
    L=[]
    for f in ft:
        a=pd.read_parquet(f.replace('tracks','arms'),columns=['event','arm','wall_max','plas_max']); e=pd.read_parquet(f.replace('tracks','events'),columns=['event','x','y','z']); t=pd.read_parquet(f,columns=['event','arm','u','v','w','tu','tv','full','own_p']); t=t[t.full&t.arm.isin([2,3])].merge(a[(a.plas_max>1.5)&(a.wall_max>.2)],on=['event','arm']).merge(e,on='event'); t['file']=f.split('/')[-1]; L.append(t)
    q=pd.concat(L,ignore_index=True); q['um']=q.u+q.tu*(35.1-q.w); q['vm']=q.v+q.tv*(35.1-q.w); q['ins']=(q.tu.abs()<.5)&(q.tv.abs()<.5); q['up']=q.um+q.tu*(413-239.6); q['uw']=q.um+q.tu*(331-239.6); q['plas_eV']=q.own_p; q['plas_bar_eV']=q.plas_max*1e6; q['wall_bar_eV']=q.wall_max*1e6; xyz=q.drop_duplicates(['file','event']).set_index(['file','event'])[['x','y','z']]
    for ch in 'AC': f=strata(q[q.arm==A4[ch]],ch).reset_index().join(xyz,on=['file','event']); ph,r=loc(f[['x','y','z']].to_numpy(),PO); print(nm,ch,'radius of the 12B from the axis 5/50/95 %',np.percentile(r,[5,50,95]).round(1)); f['toward']=np.cos(np.radians(ph-(90 if ch=='A' else 270))); f['pair']=f.kind=='pair'; S.append((nm,f.assign(ch=ch)[['ch','toward','pair']]))
out=[]
for nm,f in S:
    for ch,g in f.groupby('ch'):
        b=np.digitize(g.toward,B_)-1; n=np.bincount(b,minlength=5); k=np.bincount(b,g.pair,5); out.append(dict(sample=nm,arm=ch,n=len(g),pct=100*k.sum()/len(g),**{f'p{i}':100*k[i]/n[i] for i in range(5)},**{f'e{i}':100*k[i]**.5/n[i] for i in range(5)},**{f'share{i}':n[i]/len(g) for i in range(5)}))
X=pd.DataFrame(out); print(X.round(3).to_string()); X.to_csv(O+'side3.csv',index=False)
for ch in 'AC':
    g=X[X.arm==ch]; p=g[[f'p{i}' for i in range(5)]].to_numpy(); e=g[[f'e{i}' for i in range(5)]].to_numpy(); w=e**-2; m=(p*w).sum(0)/w.sum(0); em=w.sum(0)**-.5; sh=g[g['sample']=='b12test (10,4.5)'][[f'share{i}' for i in range(5)]].to_numpy()[0]; print(ch,'all samples by side',m.round(3),'±',em.round(3),'chi2 between samples %.1f/%d'%((((p-m)/e)**2).sum(),p.size-5),'| at (10,4.5): %.3f ± %.3f'%((m*sh).sum(),np.sqrt((em**2*sh**2).sum())))
