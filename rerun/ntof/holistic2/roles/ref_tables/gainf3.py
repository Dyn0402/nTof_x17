"""gainf3.py -- (4) continued.  The tests against run, hour, T, P in gainf2 are forced to zero, because the gain of each acquisition is the median of the same tracks.  Here: tests that are not forced; and the cost of f >= 0.85 in real tracks, with the X-rays subtracted from the side band of the miss distance"""
import pandas as pd,numpy as np; pd.set_option('display.width',220)
D=pd.read_parquet('cache/own.parquet'); D['l']=np.log(D.q_rel); D['at']=np.hypot(D.tanx,D.tany); s=lambda x:(np.quantile(x,.84)-np.quantile(x,.16))/2; O=[]
G=pd.read_csv('/home/dylan/PycharmProjects/nTof_x17/rerun/ntof/pass2/r4/cal/gain_tag.csv')
for a in 'ACD':
    q=D[(D.arm==a)&(D.nt==1)&~D.low_charge&~D.point_like&(D.ms>=26)&np.isfinite(D.l)].copy(); g=G[G.arm==a].set_index('tag'); 
    i=q[q.gain_src==2]; m=lambda v:(np.median(v),1.25*np.std(np.clip(v,-1.5,1.5))/len(v)**.5); r=i.groupby('tag').l.agg(['median','size']); r=r[r['size']>=25]
    print(a,'n',len(q),'width',round(s(q.l),4),'| interpolated acquisitions: n %d in %d tags, median %.4f +- %.4f, tag scatter %.3f (stat %.3f)'%(len(i),i.tag.nunique(),*m(i.l),s(r['median']) if len(r)>5 else np.nan,(1.25*.37/r['size']**.5).mean()))
    # half split: gain of the tag from event ids mod 4 <2, applied to the others
    e=q.event_id%4<2; h=q[e].groupby('tag').l.agg(['median','size']); o=q[~e]; t=o.groupby('tag').l.agg(['median','size']); j=h.join(t,lsuffix='1',rsuffix='2'); j=j[(j.size1>60)&(j.size2>60)]; print('   half against half per tag: difference s68 %.3f, expected stat %.3f'%(s(j.median1-j.median2),(1.25*.37*np.sqrt(1/j.size1+1/j.size2)).median()))
    # drift inside an acquisition (~4.7 min)
    fr=(q.t_wall-q.groupby('tag').t_wall.transform('min'))/(q.groupby('tag').t_wall.transform('max')-q.groupby('tag').t_wall.transform('min')); z=q.groupby(pd.cut(fr,5,labels=False)).l.median(); print('   inside an acquisition, fifths:',z.round(4).tolist())
    # position map stable? early runs against late runs
    c=(q.x_local//40)*100+(q.y_local//40); mid=q.run.median(); u=pd.DataFrame({k:q[w].groupby(c[w]).l.median() for k,w in(('e',(q.run<118)),('l',q.run>=140))}); nn=q.groupby(c).size(); u=u[nn.reindex(u.index)>4000]; dd=(u.l-u.e).dropna(); print('   map, runs >= 140 minus < 118, 40 mm cells: n %d s68 %.3f min %.3f max %.3f'%(len(dd),s(dd),dd.min(),dd.max())); 
    print('   |tan| slices at the same cell-average: median ln q', q.groupby(pd.cut(q['at'],[0,.05,.1,.2,.3,.4,.5,.71],labels=False)).l.median().round(3).tolist())
    # --- cost of the f cut
    L=D[(D.arm==a)&(D.ms>=26)&~D.low_charge&~D.corner_fake]; b=[0,.05,.1,.2,.3,.4,.5,.71]
    for lab,k in(('single',L.nt==1),('pair',L.nt>=2)):
        for lo,hi in zip(b[:-1],b[1:]):
            w=L[k&(L['at']>=lo)&(L['at']<hi)]; d=w.dca_source_mm.abs(); I=d<20; S=(d>=45)&(d<95)       # the density of X-ray points against the miss distance is taken from 45-95 mm and scaled with the width (20 against 50)
            nI,nS,pI,pS=I.sum(),S.sum(),(I&w.point_like).sum(),(S&w.point_like).sum(); real=nI-nS*.4; cost=(pI-pS*.4)/real if real>0 else np.nan; O.append(dict(arm=a,sample=lab,tan=f'{lo}-{hi}',near=nI,near_point=pI,side=nS,side_point=pS,cost_pct=100*cost,err=100*np.sqrt(pI+.16*pS)/max(real,1),raw_pct=100*w.point_like.mean()))
O=pd.DataFrame(O); print(O.round(3).to_string()); O.to_csv('fcut_cost.csv',index=False)
