exec(open('t4.py').read().split("if __name__")[0]); O=json.load(open('fit.json'))
f=lambda z:'%+.4f+-%.4f'%(z.median(),1.25*(z.quantile(.84)-z.quantile(.16))/2/max(len(z),1)**.5)
G=pd.read_parquet('g.parquet',columns=['arm','cos','u','last','next','l','x_local','y_local','at','t_since_flash_ns','dca_source_mm','event_id','tag'])
q=pd.read_parquet('../scout9/tr.parquet',columns=['arm','tag','event_id','track_id','q_rel','t_wall','x_local','p0_x','p0_y','p0_z','d_x','d_y','d_z','t_since_flash_ns','intensity_e10','point_like','x_n_strips','y_n_strips','low_charge','run']); q['arm']=q.arm.astype(str)
print('q_rel known: beam',q.q_rel[q.t_wall.notna()].notna().mean(),'beam-off',q.q_rel[q.t_wall.isna()].notna().mean())
q=q[q.t_wall.notna()&(q.t_since_flash_ns>26e6)&q.arm.isin(list('ACD'))&(q.run.astype(str)!='run_79')]; q['u']=q.t_wall-7200
b=pd.read_parquet('../scout9/b.parquet'); b['u']=b.t0-7200
res={}
for a in 'ACD':
    o=O[a]; k,T,A=o['k'],o['T'],o['c'][-1]; M=-A*S(k,T); d=q[q.arm==a].copy(); d['M']=np.interp(d.u,U,M)
    ac=d.arm!='D'; Z=(0-14.8,-9.5) # source x, z
    if a!='D': d['v']=d.p0_x-d.d_x/d.d_z*(d.p0_z-Z[1]); d['w']=d.p0_x
    else: d['v']=d.p0_z-d.d_z/d.d_x*(d.p0_x-Z[0]); d['w']=d.p0_z
    c=d.v.median(); 
    e=d[(d.v-c).abs()<40]; qs=[e.M.quantile(x) for x in(0,.35,.7,.9,.97,1)]; lab=pd.cut(e.M,qs,labels=False,include_lowest=True); g=e.groupby(lab)
    lr=np.log(e.q_rel); print(a,'M bins',g.M.median().round(3).tolist(),'\n   ln q_rel',[f(lr[lab==i]) for i in range(5)])
    # angle scale: lever slope of v on w (even-weighted fit)
    sl=[]
    for i in range(5):
        z=e[lab==i]; x=z.w-e.w.mean(); p,cov=np.polyfit(x,z.v,1,cov=True); sl.append('%.4f+-%.4f; centre %+.3f+-%.3f'%(p[0],cov[0,0]**.5,z.v.mean()-e.v.mean(),z.v.std()/len(z)**.5))
    print('   d(v)/d(w), centre [mm]',sl)
    # efficiency: tracks per late trigger of this arm
    b['M']=np.interp(b.u,U,M); h=b[(b[a+'_l']>0)&(b.I>600)]; lb=pd.cut(h.M,[-1]+qs[1:5]+[1],labels=False); gg=h.groupby(lb)[[a+'t28_74',a+'_l']].sum(); e_=gg.iloc[:,0]/gg.iloc[:,1]; print('   tracks / late trigger',[('%.4f+-%.4f'%(x,(x*(1-min(x,.99))/n)**.5)) for x,n in zip(e_,gg.iloc[:,1])])
    print('   low_charge share %',[round(100*z,3) for z in g.low_charge.mean()],'strips x',g.x_n_strips.mean().round(3).tolist(),'point-like %',[round(100*z,3) for z in g.point_like.mean()])
# 12B electrons against beam-off muons, same place, |tan| < .25
r=pd.read_parquet('r.parquet',columns=['arm','smp','u','last','l','x_local','y_local','at','t_since_flash_ns'])
for a in 'AC':
    d=r[(r.arm==a)&(r['at']<.25)].copy(); d['c']=((d.x_local+200)//25).astype(int)*100+((d.y_local+200)//25).astype(int); m=d[(d.smp=='off')&(d['last']<7200)].groupby('c').l.agg(['median','size']); m=m[m['size']>25]['median']; e=d[(d.smp=='on')&d.c.isin(m.index)]; mm=e.groupby('c').l.median(); print(a,'12B in beam minus muons 0-2 h after beam, same 25 mm cells',(mm-m.reindex(mm.index)).describe()[['mean','std','count']].round(3).to_dict())
R=pd.read_csv('../scout9/cos_tags2.csv').drop_duplicates('tag'); hrs=R.clean.sum()*300/3600; print('clean beam-off hours ~',hrs)
