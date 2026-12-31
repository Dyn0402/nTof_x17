from b1 import *
from c1 import nohole
MP=json.load(open('maps.json')); p=pd.read_parquet('mup.parquet')
for a,o in(('A','C'),('C','A')):   # scale of the muon angle after the map
    z=p[(p['rx'+o].abs()<60)&(p['ry'+o].abs()<60)&(p['ry'+a].abs()<60)&(p['rx'+a].abs()<80)&(p.lx.abs()<.35)]; x,r=z.lx.to_numpy(),z['rx'+a].to_numpy()/1e3; s=((x-x.mean())*(r-np.median(r))).sum()/((x-x.mean())**2).sum(); print(a,'muon tan scale error %.4f +- %.4f'%(s,r68(r)/np.sqrt(((x-x.mean())**2).sum())))
for a in 'ACD':
    d=data(a); d=d[d.E.between(3,9)]; q=model(t,a,'full',rng); q=q[q.E.between(3,9)].copy(); D=239.6 if a!='D' else 239.1; q['u']=q.x-L[a]*(q.x-q.s*np.sqrt(1+q.tx**2))/D; u=d.x_local-L[a]*d.tanx; mp=look(np.array(MP[a]['d_mm']),d.x_local.to_numpy(),d.y_local.to_numpy())
    f=lambda v:[(abs(v-np.median(v[abs(v-np.median(v))<60]))<30).mean(),(abs(v-np.median(v[abs(v-np.median(v))<60]))>60).mean()]
    print(a,'share <30, >60 mm: data %.4f %.4f'%tuple(f(u.to_numpy())),'after map %.4f %.4f'%tuple(f((u-mp).to_numpy())),'sim (no background) %.4f %.4f'%tuple(f(q.u.to_numpy())))
    h=~d.index.isin(nohole(d,a).index)&d.x_local.abs().lt(95)&d.y_local.between(-125,60); print('    share of tracks in the hole columns %.3f, their share >60 mm %.4f, others %.4f'%(h.mean(),f(u.to_numpy())[1] if 0 else (abs(u-u.median())>60)[h].mean(),(abs(u-u.median())>60)[~h].mean()))
