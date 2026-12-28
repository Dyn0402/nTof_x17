"""lowq3.py -- share of pairs with BOTH tracks below 0.85 of the local single-track median, by |dt|; independent expectation; simulation; muons; overlays of real tracks"""
from lib2 import *; from sim12 import tr,ok
e=np.arange(-212.5,213,25); b=pd.read_parquet(S+'trk_beam.parquet',columns=['arm','x_local','y_local','q_total','trig_this_arm','tag','event_id']); b=b[b.trig_this_arm.fillna(False).astype(bool)]; o=pd.read_parquet(S+'trk_off.parquet',columns=['arm','x_local','y_local','q_total','tag','event_id','nrun']); o=o[o.nrun>=84]
PB=pd.read_parquet(S+'pairs_beam.parquet'); PO=pd.read_parquet(S+'pairs_off.parquet'); Q=pd.concat([pd.read_parquet(S+'sim_pairs.parquet'),pd.read_parquet(S+'simold_pairs.parquet')])
def gm(d): g=d.groupby([pd.cut(d.x_local,e,labels=False),pd.cut(d.y_local,e,labels=False)]).q_total.median(); return lambda x,y:pd.MultiIndex.from_arrays([pd.cut(x,e,labels=False),pd.cut(y,e,labels=False)]).map(g).to_numpy(float)
for a in 'AC':
    for nm,d,P in (('beam',b,PB),('muon',o,PO)):
        d=d[d.arm==a]; g=gm(d); s=(d.q_total/g(d.x_local,d.y_local)); s=s[~d.duplicated(['tag','event_id'],keep=False)]; f=(s<.85).mean(); p=P[(P.arm==a)&P.kept].copy(); p['u1']=p.q1/g(p.x1,p.y1); p['u2']=p.q2/g(p.x2,p.y2); 
        for l,h in ((0,60),(60,120),(120,240),(240,900)):
            z=p[p.dt.abs().between(l,h,inclusive='left')&(p.sep>24)]; lo=(z.u1<.85)&(z.u2<.85); print(a,nm,f'|dt| {l}-{h}',len(z),'both low %.3f +- %.3f'%(lo.mean(),(lo.mean()*(1-lo.mean())/len(z))**.5),'share low track1 %.3f track2 %.3f'%((z.u1<.85).mean(),(z.u2<.85).mean()),'product %.3f'%((z.u1<.85).mean()*(z.u2<.85).mean()),'singles^2 %.3f'%f**2, 'corr ln u %.2f'%np.corrcoef(np.log(z.u1),np.log(z.u2))[0,1])
    q=Q[(Q.arm==a)&(Q.sep>24)]; m={'A':3424.,'C':3446.}[a]; u1,u2=q.q1/m,q.q2/m; w=q.w/q.w.sum(); print(a,'sim both low %.3f'%(w[(u1<.85)&(u2<.85)].sum()),'low1 %.3f low2 %.3f'%(w[u1<.85].sum(),w[u2<.85].sum()),'corr %.2f'%np.corrcoef(np.log(u1),np.log(u2))[0,1],len(q))
    for src,fs,do in (('real 145',W2+f'holistic/digi/bench_{a}_real_s1.parquet',W2+f'holistic/digi/bench_{a}_real_donors.parquet'),('digi',W2+f'holistic/digi/bench_{a}_digi_s1.parquet',W2+f'holistic/digi/bench_{a}_digi_donors.parquet')):
        d=pd.read_parquet(fs); md=pd.read_parquet(do).q.median(); R=[]
        for r in d.itertuples():
            for_=[]; g=[(X['p0'],Y['p0'],X['q_sum']+Y['q_sum']) for X,Y in tr(r.cand) if ok(X,Y)]
            if len(g)==2 and max(abs(g[0][0]-g[1][0]),abs(g[0][1]-g[1][1]))>24: R.append((g[0][2]/md,g[1][2]/md,(r.q_a)/md,(r.q_b)/md))
        R=np.array(R); print(a,'overlay',src,len(R),'both low %.3f, donors alone %.3f'%(((R[:,0]<.85)&(R[:,1]<.85)).mean(),((R[:,2]<.85)&(R[:,3]<.85)).mean()),'sum ratio %.3f'%np.median((R[:,0]+R[:,1])/(R[:,2]+R[:,3])))
