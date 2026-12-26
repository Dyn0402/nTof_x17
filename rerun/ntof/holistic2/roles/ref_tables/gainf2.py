import pandas as pd,numpy as np; pd.set_option('display.width',220)
D=pd.read_parquet('cache/own.parquet'); E=pd.read_csv('../../holistic/dedx/gain_env.csv').drop_duplicates('tag').set_index('tag'); D['T']=D.tag.map(E['T3']);D['P']=D.tag.map(E['P']); D['l']=np.log(D.q_rel); D['hour']=(D.t_wall%86400)/3600; D['at']=np.hypot(D.tanx,D.tany)
L=D[(D.ms>=26)&(D.run>=84)]; print('spearman-like table: spread of the medians of ln q_rel over bins (weighted rms, statistical part removed) and of the point-like share'); O=[]
B={'run':L.run,'hour of day':(L.hour//3),'temperature (3 h mean)':pd.qcut(L['T'],8,labels=False,duplicates='drop'),'pressure':pd.qcut(L.P,8,labels=False,duplicates='drop'),'x':(L.x_local//40),'y':(L.y_local//40),'x-y cell 40 mm':(L.x_local//40)*100+(L.y_local//40),'time since flash':pd.cut(L.ms,[26,30,35,40,45,50,55,60,65,74],labels=False),'|tan|':pd.cut(L['at'],[0,.05,.1,.2,.3,.4,.5,.71],labels=False),'intensity':(L.intensity_e10>600).astype(int)}
for a in 'ACD':
    m=(L.arm==a)&(L.nt==1)&~L.low_charge
    for n,b in B.items():
        g=L[m].groupby(b[m]); q=g.l.agg(['median','size','std']); q=q[q['size']>300]; e=1.25*q['std']/q['size']**.5; w=q['size']; mu=np.average(q['median'],weights=w); v=np.average((q['median']-mu)**2-e**2,weights=w)
        p=g.point_like.agg(['mean','size']); p=p[p['size']>300]; pb=np.average(p['mean'],weights=p['size']); ep=np.sqrt(pb*(1-pb)/p['size']); c2=(((p['mean']-pb)/ep)**2).sum()
        O.append(dict(arm=a,against=n,nbin=len(q),lnq_rms=np.sqrt(max(v,0)),lnq_min=q['median'].min()-mu,lnq_max=q['median'].max()-mu,point_mean=100*pb,point_min=100*p['mean'].min(),point_max=100*p['mean'].max(),chi2_ndf=c2/(len(p)-1)))
O=pd.DataFrame(O); print(O.round(3).to_string()); O.to_csv('gain_flat.csv',index=False)
print('two-track events: share with a point-like track, by time and |tan| of the track'); 
for a in 'ACD':
    for lab,m in(('single',L.nt==1),('two or more',L.nt>=2)):
        s=L[(L.arm==a)&m]; print(a,lab,len(s),'point %.3f %%'%(100*s.point_like.mean()),'by |tan|',(100*s.groupby(pd.cut(s['at'],[0,.05,.1,.2,.3,.4,.5,.71]),observed=True).point_like.mean()).round(2).to_dict())
print('time slices from 8 ms');s=D[(D.run>=84)&(D.nt==1)]; print((100*s.groupby(['arm',pd.cut(s.ms,[8,12,16,20,26,35,50,74])],observed=True).point_like.mean()).unstack().round(3).to_string()); print(s[~s.low_charge].groupby(['arm',pd.cut(s.ms,[8,12,16,20,26,35,50,74])],observed=True).l.median().unstack().round(3).to_string())
