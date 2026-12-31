import pandas as pd,numpy as np,json
r=pd.read_parquet('tpb.parquet'); r=r[~((r.x0.abs()<20)&(r.y0.abs()<45))]; r['aty']=r.ty.abs(); r['atx']=r.tx.abs(); B=np.array([0,.03,.06,.1,.15,.2,.3,.4,.5]); T={}
def rt(q,c,k='g'):
    a=q[q[c]<.13][k]; b=q[q[c].between(.13,.3)][k]; m,n=a.mean(),b.mean(); return m/n,m/n*np.sqrt((1-m)/m/len(a)+(1-n)/n/len(b))
for p in 'AC':
    q=r[r.probe==p]; print(p,{c+' '+k:'%.3f +- %.3f'%rt(q,c,k) for c in('aty','atx') for k in('g','any')},'far only ty %.3f +- %.3f'%rt(q[q.x0.abs()>60],'aty'), 'both flat (ty,tx<.1)/(rest<.3) %.3f'%(q[(q.aty<.1)&(q.atx<.1)].g.mean()/q[((q.aty>.1)|(q.atx>.1))&(q.aty<.3)&(q.atx<.3)].g.mean()))
    for c in('aty','atx'): g=q.groupby(pd.cut(q[c],B),observed=False).g; T[p+c]=(g.mean()/q[q[c]<.3].g.mean()).tolist(); T[p+c+'e']=(g.sem()/q[q[c]<.3].g.mean()).tolist()
a,c=rt(r[r.probe=='A'],'aty'),rt(r[r.probe=='C'],'aty'); print('A x C, flat (<.13) over .13-.3: %.3f +- %.3f'%(a[0]*c[0],a[0]*c[0]*np.hypot(a[1]/a[0],c[1]/c[0]))); json.dump(T,open('effslope.json','w'))
# beam-off: among tags with any track near, gated share; and any near
d=pd.read_parquet('off.parquet'); d['tag']=d.tag.astype(str); d['tx']=d.d_x/d.d_z; d['ty']=d.d_y/d.d_z
XC=dict(A=-16.35,C=17.3)
for t,p in(('C','A'),('A','C')):
    a=d[(d.arm==t)&d.gated].copy(); z=239.6 if p=='A' else -239.6; a['xp']=a.p0_x+a.tx*(z-a.p0_z)-XC[p]; a['yp']=a.p0_y+a.ty*(z-a.p0_z); a=a[(a.xp.abs()<140)&(a.yp.abs()<130)]; b=d[d.arm==p][['tag','event_id','p0_x','p0_y','gated','tx','ty']]; j=a[['tag','event_id','xp','yp','tx','ty']].reset_index(names='i').merge(b,on=['tag','event_id'],suffixes=('','_p'))
    j=j[((j.p0_x-XC[p]-j.xp).abs()<25)&((j.p0_y-j.yp).abs()<25)]; e=j.groupby('i').agg(g=('gated','max'),ty=('ty','first')); print('beam-off probe',p,'gated share of tags with any track near, by |ty|',e.groupby(pd.cut(e.ty.abs(),B),observed=False).g.mean().astype(float).round(2).tolist(),'n',e.groupby(pd.cut(e.ty.abs(),B),observed=False).size().tolist())
