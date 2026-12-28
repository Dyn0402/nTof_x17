"""sim12.py [A|C steps sel out-glob outname] -- all good tracks of the digitised 12B events (geant's sample, dig/out) in the data's frame, with the true electron behind each view -> sim_trk_{A,C}.parquet, sim_ev_{A,C}.parquet"""
from lib2 import *; import glob,sys
D=W2+'holistic2/geant/dig/'
def tr(js):
    by={}
    for c in json.loads(js) if isinstance(js,str) else []:
        if (c.get('track_id') if c.get('track_id') is not None else -1)>=0: by.setdefault(c['track_id'],{})[c['plane']]=c
    return [(d['x'],d['y']) for d in by.values() if len(d)==2]
def ok(x,y): return all([x['track_gated'] and y['track_gated'],abs(x['tan_theta'])<.5 and abs(y['tan_theta'])<.5,x['t0']<=300 and y['t0']<=300,not(x['n_flagged_strips']>=x['n_strips'] or y['n_flagged_strips']>=.5*y['n_strips']),min(x['n_sig5'],y['n_sig5'])>=1])
def table(outs,steps):
    x=steps; k=x.key.to_numpy(); sv=x[['trackID','u','v','w']].to_numpy(); L=[];E=[]
    for q in outs.itertuples():
        i,j=np.searchsorted(k,[q.key,q.key+1]); z=sv[i:j]; ids=np.unique(z[:,0]); al=tr(q.cand); n=0
        for X,Y in al:
            if not ok(X,Y): continue
            x0,y0=199.4-X['p0'],Y['p0']-199.4; rx=abs(x0+X['tan_theta']*(z[:,3]-35.1)-z[:,1]); ry=abs(y0+Y['tan_theta']*(z[:,3]-35.1)-z[:,2]) if False else abs(Y['p0']-199.4-Y['tan_theta']*(z[:,3]-35.1)-z[:,2]); mx=min((np.quantile(rx[z[:,0]==t],.3),t) for t in ids); my=min((np.quantile(ry[z[:,0]==t],.3),t) for t in ids)
            L.append(dict(key=q.key,kind=q.kind,x=x0,y=y0,tx=X['tan_theta'],ty=-Y['tan_theta'],q=X['q_sum']+Y['q_sum'],f=min(f3(X['q_profile']),f3(Y['q_profile'])),t0x=X['t0'],t0y=Y['t0'],nsx=X['n_strips'],nsy=Y['n_strips'],chi=max(X['chi2']/X['dof'],Y['chi2']/Y['dof']),mx=int(mx[1]),my=int(my[1]),real=mx[0]<8 and my[0]<8,resc=bool(X['rescued'] or Y['rescued']),child=bool(X['split_child'] or Y['split_child']))); n+=1
        E.append(dict(key=q.key,kind=q.kind,ov=q.ov,n=n,nall=len(al)))
    return pd.DataFrame(L),pd.DataFrame(E)
if __name__=='__main__':
    for a in 'AC':
        o=pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(D+f'out/{a}_*.parquet'))]); s=pd.read_parquet(D+f'steps_{a}.parquet',columns=['key','trackID','u','v','w']); L,E=table(o,s); L.to_parquet(S+f'sim_trk_{a}.parquet'); E.to_parquet(S+f'sim_ev_{a}.parquet'); print(a,len(E),len(L),'real',L.real.mean(),E.groupby('kind').n.value_counts().unstack().to_dict()); g=L[L.real]; print('pointing x width %.1f wrong %.1f, y %.1f wrong %.1f'%tuple((np.subtract(*np.percentile(v,[84,16]))/2) for v in (g.x-ZM*g.tx,g.x+ZM*g.tx,g.y-ZM*g.ty,g.y+ZM*g.ty)),'median',(g.x-ZM*g.tx).median(),(g.y-ZM*g.ty).median())
