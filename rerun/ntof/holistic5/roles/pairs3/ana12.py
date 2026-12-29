"""ana12.py ARM [tag] -- digitised single 12B electrons: share found (good track, both views within 8 mm of the true line at the mesh) for own-trigger electrons and for second electrons (wall > 12 mV, any plastic), against energy; angle errors in the two views (reconstructed minus true direction at the entrance of the gap) -> dig/ev_{arm}{tag}.parquet"""
import sys,json,numpy as np,pandas as pd
arm=sys.argv[1]; TG=sys.argv[2] if len(sys.argv)>2 else ''; s=pd.read_parquet(f'dig/sel_{arm}.parquet').set_index('event'); g=pd.read_parquet(f'dig/out_{arm}{TG}.parquet')
def tr(js):
    by={}
    for c in json.loads(js) if isinstance(js,str) else []:
        if (c.get('track_id') if c.get('track_id') is not None else -1)>=0: by.setdefault(c['track_id'],{})[c['plane']]=c
    return [(d['x'],d['y']) for d in by.values() if len(d)==2]
def ok(x,y): return all([x['track_gated'] and y['track_gated'],abs(x['tan_theta'])<.5 and abs(y['tan_theta'])<.5,x['t0']<=300 and y['t0']<=300,not(x['n_flagged_strips']>=x['n_strips'] or y['n_flagged_strips']>=.5*y['n_strips']),min(x['n_sig5'],y['n_sig5'])>=1])
T=[(r.event,[t for t in tr(r.cand) if ok(*t)],tr(r.cand)) for r in g.itertuples()]; FR={}
for i,(pl,u) in enumerate((('x','um'),('y','vm'))):
    p=np.array([(t[0][i]['p0'],s.loc[e,u],t[0][i]['tan_theta'],s.loc[e,'t'+u[0]]) for e,t,_ in T if len(t)==1]).T; b=max(((np.histogram(p[1]-q*p[0],np.arange(-420,420,2.))[0].max(),q) for q in (1,-1))); q=b[1]; h,ed=np.histogram(p[1]-q*p[0],np.arange(-420,420,2.)); c=ed[h.argmax()]+1; w=p[1]-q*p[0]; off=np.median(w[abs(w-c)<4]); k=abs(w-off)<8; st=np.sign(np.corrcoef(p[2][k],p[3][k])[0,1]); sl=np.polyfit(p[3][k],st*p[2][k],1); FR[pl]=(q,off,st); print(arm,pl,'sign',q,'offset %.1f'%off,'within 8 mm %.3f'%k.mean(),'tan sign',st,'slope %.3f offset %.4f'%tuple(sl))
R=[]
for e,t,a in T:
    z=s.loc[e]; r=dict(event=e,n=len(t),nraw=len(a),found=False,ex=np.nan,ey=np.nan,qx=np.nan,qy=np.nan,xonly=False)
    for X,Y in t:
        dx=FR['x'][0]*X['p0']+FR['x'][1]-z.um; dy=FR['y'][0]*Y['p0']+FR['y'][1]-z.vm
        if abs(dx)<8 and abs(dy)<8: r.update(found=True,ex=FR['x'][2]*X['tan_theta']-z.tu,ey=FR['y'][2]*Y['tan_theta']-z.tv,qx=X['q_sum'],qy=Y['q_sum'],dx=dx,dy=dy); break
    R.append(r)
R=pd.DataFrame(R).merge(s.reset_index()[['event','um','vm','tu','tv','ke','tr','wmv','nfull','plas_max','own_p','own_w','w_lo','w_hi']],on='event'); R.to_parquet(f'dig/ev_{arm}{TG}.parquet'); s68=lambda v:1e3*np.percentile(abs(v-np.median(v)),68)
own=R[R.tr]; sec=R[R.wmv>12]; ALL=s[s.wmv>12]; ft=ALL.tr.mean(); f=lambda q:'%.3f +- %.3f (%d)'%(q.found.mean(),np.sqrt(q.found.mean()*(1-q.found.mean())/max(len(q),1)),len(q))
a0,b0=sec[sec.tr].found.mean(),sec[~sec.tr].found.mean(); e0,e1=[np.sqrt(z*(1-z)/n) for z,n in ((a0,sec.tr.sum()),(b0,(~sec.tr).sum()))]; q0=ft+(1-ft)*b0/a0; print('trigger share of second electrons %.3f; second / own = %.3f +- %.3f'%(ft,q0,(1-ft)*b0/a0*np.hypot(e0/a0,e1/b0))); print('found: own trigger',f(own),'| wall > 12 mV',f(sec),'| of these no trigger',f(sec[~sec.tr])); print('charge of found own-trigger tracks: median x %.0f, y/x %.3f'%(own.qx.median(),(own.qy/own.qx).median()))
for a,b in ((0,1),(1,2),(2,3),(3,4.5),(4.5,6),(6,8),(8,13)): q=sec[(sec.ke>=a)&(sec.ke<b)]; print('ke %.1f-%.1f'%(a,b),f(q),'s68 x %.0f y %.0f mrad'%(s68(q.ex.dropna()),s68(q.ey.dropna())) if q.found.sum()>20 else '')
for nm,q in (('own',own),('second',sec)): print(nm,'angle error s68 x %.0f y %.0f, s95 x %.0f y %.0f mrad'%(s68(q.ex.dropna()),s68(q.ey.dropna()),1e3*np.percentile(abs(q.ex.dropna()-q.ex.median()),95),1e3*np.percentile(abs(q.ey.dropna()-q.ey.median()),95)))
print('position um bins',[(int(a),f(sec[(sec.um>=a)&(sec.um<a+50)])) for a in range(-200,200,50)])
