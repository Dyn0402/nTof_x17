"""sim_pred.py -- 12B prediction of the second-track fraction from the digitised sample, with every reconstructed track matched to the electron that made it.
Every second track is 'secondary' (sits on another true electron of the event), 'split' (on the same electron) or 'noise' (no true electron within 10 mm: a track of the recorded noise trigger).  Nothing is replaced by an outside fake rate."""
from lib import *; import json
W='/media/ucla/work/ntof_pass2/g4lib2/b12_digi/'; st=json.load(open(W+'strata.json')); T=sum(st.values())
def tr(js):
    by={}
    for c in json.loads(js) if isinstance(js,str) else []:
        if c.get('track_id',-1)>=0: by.setdefault(c['track_id'],{})[c['plane']]=c
    return [(d['x'],d['y']) for d in by.values() if len(d)==2]
def ok(x,y): return all([x['track_gated'] and y['track_gated'],abs(x['tan_theta'])<.5 and abs(y['tan_theta'])<.5,x['t0']<=300 and y['t0']<=300,not(x['n_flagged_strips']>=x['n_strips'] or y['n_flagged_strips']>=.5*y['n_strips']),min(x['n_sig5'],y['n_sig5'])>=1])
if __name__=='__main__':
    S=pd.read_parquet(W+'steps.parquet',columns=['eventID','trackID','armID','u','v','w','edep','file','ke']); S['eventID']=(S.file.str[-3:].astype(int)*10**6+S.eventID.to_numpy())*4+S.armID; S=S.drop(columns='file').sort_values('eventID'); idx=S.eventID.to_numpy(); sv=S[['trackID','u','v','w','edep','ke']].to_numpy()
    rows=[]
    for a in 'AC':
        R=pd.read_parquet(W+f'b12_{a}.parquet',columns=['eventID','file','cand','event_id'])
        for eid,k,js,ov in R.itertuples(index=False):
            i,j=np.searchsorted(idx,[eid,eid+1]); s=sv[i:j]; ids=np.unique(s[:,0]); ext={t:np.ptp(s[s[:,0]==t][:,3]) for t in ids}; g=[t for t in tr(js) if ok(*t)]
            for n,(x,y) in enumerate(g):
                u=199.4-x['p0']+x['tan_theta']*(s[:,3]-35.1); v=y['p0']-199.4-y['tan_theta']*(s[:,3]-35.1); d=np.maximum(abs(u-s[:,1]),abs(v-s[:,2])); best=(None,1e9)
                for t in ids:
                    m=s[:,0]==t; dd=np.sort(d[m]); q=dd[max(0,int(.3*len(dd))-0)] if len(dd)>2 else dd[-1]
                    if q<best[1]: best=(t,q)
                m=s[:,0]==best[0]; rows.append(dict(arm=a,file=k,eventID=eid,ov=ov,n=len(g),trk=n,p0x=x['p0'],p0y=y['p0'],tx=x['tan_theta'],ty=y['tan_theta'],t0=(x['t0']+y['t0'])/2,q=x['q_sum']+y['q_sum'],chi2x=x['chi2']/max(x['dof'],1),chi2y=y['chi2']/max(y['dof'],1),nx=x['n_strips'],ny=y['n_strips'],split=bool(x.get('split_child') or y.get('split_child')),match=best[0],dist=best[1],ext=ext[best[0]],ke=s[m,5].max(),prim=best[0]==min(ids,key=lambda t:-s[s[:,0]==t][:,5].max())))
    X=pd.DataFrame(rows); X.to_parquet('cache/sim_tracks.parquet'); NEV=pd.read_parquet(W+'b12_A.parquet',columns=['file']).file.value_counts().to_dict()
    print(X.dist.describe(percentiles=[.5,.8,.9,.95,.99])); out=[]
    for a in 'AC':
        x=X[X.arm==a].copy(); x['good']=x.dist<10; e=x[x.good].groupby(['file','eventID']).agg(n=('match','size'),k=('match','nunique')).reset_index(); den=sum(st[k]/T*(e.file==k).sum()/NEV[k] for k in st)
        for lab,m in (('secondary (>= 2 electrons)',e.k>=2),('split (same electron)',(e.k==1)&(e.n>=2))):
            c={k:int(((e.file==k)&m).sum()) for k in st}; f=sum(st[k]/T*c[k]/NEV[k] for k in st)/den; ef=sum((st[k]/T/NEV[k])**2*max(c[k],1) for k in st)**.5/den; out.append(dict(arm=a,what=lab,**c,frac=100*f,err=100*ef)); 
        q=x[~x.good]; c={k:int(q[q.file==k].eventID.nunique()) for k in st}; f=sum(st[k]/T*c[k]/NEV[k] for k in st)/den; out.append(dict(arm=a,what='noise-trigger track',**c,frac=100*f,err=0,)); print(a,'noise tracks per overlay trigger',q.groupby('ov').size().sort_values(ascending=False).head(8).to_dict())
    O=pd.DataFrame(out); print(NEV); print(O.round(3).to_string()); O.to_csv('sim_prediction.csv',index=False)
