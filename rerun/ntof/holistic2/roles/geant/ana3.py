"""ana3.py -- the digitised events of digi3.py: tracks matched to true electrons (rule of holistic/digi/ana.py: both views within 8 mm of a true track), the shape f of each track (close/blob.py: best 3 drift bins, smaller view), kept second track = exactly two matched tracks with f < 0.85 (close/pairs.py) -> dig/new_events_{A,C}.parquet (key, kind, born, s_true, found1, keep, s_found, keep_all = without the f cut, fm)"""
import json,glob,numpy as np,pandas as pd; S='/media/ucla/work/ntof_pass2/holistic2/geant/dig/'
def f3(p,n=3):
    p=np.clip(np.asarray(p,float),0,None); s=p.sum()
    if s<=0: return np.nan
    return np.convolve(p,np.ones(n),'full')[n-1:].max()/s
def tr(js):
    by={}
    for c in json.loads(js) if isinstance(js,str) else []:
        if (c.get('track_id') if c.get('track_id') is not None else -1)>=0: by.setdefault(c['track_id'],{})[c['plane']]=c
    return [(d['x'],d['y']) for d in by.values() if len(d)==2]
def ok(x,y): return all([x['track_gated'] and y['track_gated'],abs(x['tan_theta'])<.5 and abs(y['tan_theta'])<.5,x['t0']<=300 and y['t0']<=300,not(x['n_flagged_strips']>=x['n_strips'] or y['n_flagged_strips']>=.5*y['n_strips']),min(x['n_sig5'],y['n_sig5'])>=1])
for a in 'AC':
    fs=sorted(glob.glob(S+f'out/{a}_*.parquet'))
    if not fs: continue
    s=pd.read_parquet(S+f'sel_{a}.parquet').set_index('key'); x=pd.read_parquet(S+f'steps_{a}.parquet',columns=['key','trackID','u','v','w']); k=x.key.to_numpy(); sv=x[['trackID','u','v','w']].to_numpy(); del x; R=[]
    for q in pd.concat([pd.read_parquet(f) for f in fs]).itertuples():
        i,j=np.searchsorted(k,[q.key,q.key+1]); z=sv[i:j]; ids=np.unique(z[:,0]); L=[]; ng=0
        for X,Y in tr(q.cand):
            if not ok(X,Y): continue
            ng+=1; rx=abs(199.4-X['p0']+X['tan_theta']*(z[:,3]-35.1)-z[:,1]); ry=abs(Y['p0']-199.4-Y['tan_theta']*(z[:,3]-35.1)-z[:,2])
            if min(np.quantile(rx[z[:,0]==t],.3) for t in ids)<8 and min(np.quantile(ry[z[:,0]==t],.3) for t in ids)<8: L.append((X['p0'],Y['p0'],min(f3(X['q_profile']),f3(Y['q_profile'])),X['q_sum']+Y['q_sum']))
        r=s.loc[q.key]; two=len(L)==2; fm=max(L[0][2],L[1][2]) if two else np.nan; R.append(dict(key=q.key,kind=r.kind,born=r.born,s_true=r.s,found1=len(L)>=1,n=ng,nr=len(L),keep_all=two,keep=bool(two and fm<.85),fm=fm,s_found=max(abs(L[0][0]-L[1][0]),abs(L[0][1]-L[1][1])) if two else np.nan,err=isinstance(q.error,str)))
    R=pd.DataFrame(R); R.to_parquet(S+f'new_events_{a}.parquet',index=False); O=pd.read_parquet(S+f'old_events_{a}.parquet'); print(a,len(fs),'batches',len(R),'events, errors',R.err.sum())
    print(R.groupby('kind').agg(n=('key','size'),found1=('found1','mean'),two_all=('keep_all','sum'),two_f85=('keep','sum')).round(3).to_string()); B=[0,12,24,40,60,80,120,180,400]
    for nm,d in (('new',R),('old',O)): d=d[d.kind=='pair']; g=d.groupby(pd.cut(d.s_true,B),observed=False).keep; print(nm,g.size().tolist(),g.mean().round(3).tolist(),'+-',np.sqrt(g.mean()*(1-g.mean())/g.size()).round(3).tolist())
