from cm import *
d=el('C',['x_cens_frac','x_n_flagged','x_tan_err','x_isochronous','x_n_strips','q_rel','n_cand_x']); c=27.46
p=pd.read_parquet('mup.parquet'); q=p[(p['rxA'].abs()<50)&(p['ryA'].abs()<50)&(p['ryC'].abs()<60)]
print('x | n | median u-c | hist of u-c in 15 mm bins -60..60 % | cens frac, flagged share, tan err, strips | muons |tan|<.12: n, med r, r68 | expected x from A line - x')
for lo in np.arange(0,62,2):
    z=d[(d.x_local>=lo)&(d.x_local<lo+2)&((d.u-c).abs()<60)]
    if len(z)<30: print(lo,len(z)); continue
    h=np.histogram(z.u-c,np.arange(-60,61,15))[0]; m=q[(q.x_localC>=lo)&(q.x_localC<lo+2)&(q.lx.abs()<.12)]
    print('%3d %6d %6.1f |'%(lo,len(z),z.u.median()-c),' '.join('%3d'%v for v in 100*h/h.sum()),'| %.2f %.2f %.3f %.0f iso %.2f q %.2f'%(z.x_cens_frac.mean(),(z.x_n_flagged>0).mean(),z.x_tan_err.median(),z.x_n_strips.median(),z.x_isochronous.fillna(False).astype(bool).mean(),z.q_rel.median()),'| %3d %6.1f %5.1f'%(len(m),m.rxC.median() if len(m) else 0,r68(m.rxC)))
z=d[(d.x_local>=20)&(d.x_local<30)&((d.u-c).abs()<60)]; print('C 20..30 by block of runs'); z=z.assign(rn=z.run.astype(str).str[4:].astype(int)); print(z.groupby(pd.cut(z.rn,[0,82,95,105,120,135,150,170])).u.agg(['size','median']).T.to_string()); print(z.groupby(pd.cut(z.y_local,np.arange(-160,161,40))).u.agg(['size','median']).T.to_string()); print(z.groupby('x_n_flagged').u.agg(['size','median']).T.to_string())
