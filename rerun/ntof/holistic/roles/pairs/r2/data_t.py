"""r2/data_t.py -- match's arrival time tb for every leg of my late (>= 20 ms) beam pairs and beam-off pairs (children and low charge included; NO t0 <= 300 cut: recomputed from the track table), plus one-track events -> r2/pairs_tb_{beam,cosmic}.parquet"""
import sys; sys.path[:0]=['/media/ucla/work/ntof_pass2/holistic/pairs','/media/ucla/work/ntof_pass2/holistic/match']
import lib; from lib import *; from pf import feats,Q; import glob
M='/media/ucla/work/ntof_pass2/holistic/match/'; W2='/media/ucla/work/ntof_pass2/stage2/'; n=['t0']+[f'q{int(v*100)}' for v in Q]
S=pd.read_parquet(M+'feat_AC.parquet'); PH={a:{p:{f:S[(S.arm==a)&S.intime].groupby(p+'ftst')[f].median().to_dict() for f in [p+v for v in n]} for p in 'XY'} for a in 'AC'}; EST={a:np.load(M+f'est_{a}.npz') for a in 'AC'}
def tb_of(c,a):                       # c: event_id, plane, t0, q_profile, track_id, ftst
    c=c[c.q_profile.notna()&(c.track_id>=0)]; Pm=np.vstack([np.resize(np.r_[np.asarray(p,float),np.zeros(20)],20) if len(p)<20 else np.asarray(p,float)[:20] for p in c.q_profile]); F=np.c_[c.t0.to_numpy(float),feats(c.t0.to_numpy(float),Pm)]; c=c[['event_id','plane','track_id','ftst']].copy(); z={}
    for k,v in enumerate(n): c[v]=F[:,k]
    for p in 'XY':
        x=c[c.plane==p.lower()].drop_duplicates(['event_id','track_id']).copy()
        for v in n: x[v]=x[v]-x.ftst.map(PH[a][p][p+v])
        z[p]=x.set_index(['event_id','track_id'])[n].add_prefix(p)
    x=z['X'].join(z['Y'],how='inner'); x['tb']=np.clip(x[list(EST[a]['F'])].values-EST[a]['med'],-600,600)@EST[a]['w']; return x[['tb','Xq5','Yq5']].reset_index()
def main():
    C=['tag','x_local','y_local','tanx','tany','q_total','dca_source_mm','low_charge','x_split_child','y_split_child','x_rescued','y_rescued','track_id','x_n_strips','y_n_strips','chi2dof_x','chi2dof_y']
    for name,kw in (('cosmic',dict(cosmic=True)),('beam',dict(lo=20.))):
        d=load(C,arms='AC',sel=False,**kw); d=d[d.gated&d.angle_calibrated]; d['arm']=d.arm.astype(str); d['n']=d.groupby(['ev','arm']).ms.transform('size'); d['cut300']=(d.x_t0<=300)&(d.y_t0<=300); cnt=d.drop_duplicates(['ev','arm']).assign(b=lambda x:np.digitize(x.ms,[20,25,32,42,55,76])).groupby(['arm','b']).size(); cnt.to_csv(f'r2/counts_{name}.csv')
        f1=d[d.n==1]; s=f1.sample(min(len(f1),40000),random_state=1); d=pd.concat([d[d.n==2],s]); R=[]; miss=0
        for (run,sub,tag,a),u in d.groupby([d.run.astype(str),d.subrun.astype(str),d.tag.astype(str),'arm']):
            f=f'{W2}{run}/{sub}/{a}/{run}_{sub}_{tag}_{a}.candidates.parquet'
            if not os.path.exists(f): miss+=len(u); continue
            c=pd.read_parquet(f,columns=['event_id','plane','t0','q_profile','track_id','ftst'],filters=[('event_id','in',u.event_id.tolist())]); R.append(u.merge(tb_of(c,a),on=['event_id','track_id'])) if len(c) else None
        R=pd.concat(R); R['sub_s']=R.subrun.astype(str); R=R.drop(columns=['tag','subrun']); R['run']=R.run.astype(str); R.to_parquet(f'r2/pairs_tb_{name}.parquet'); print(name,'legs',len(d),'with time',len(R),'no file',miss,cnt.to_dict(),flush=True)
if __name__=='__main__': main()
