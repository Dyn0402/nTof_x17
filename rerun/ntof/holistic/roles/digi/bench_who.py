"""bench_who.py -- which donors are lost in overlays (> 80 mm): rescued head-on views, slope, strips; concentration over donors"""
from bench_ana import *
for a in 'AC':
    for s in ('real','digi'):
        r=getb(a,s); r=r[r.sep>80]; d=pd.read_parquet(O+f'bench_{a}_{s}_donors.parquet').set_index('e'); C=[{z['plane']:z for z in json.loads(c)} for c in d.cand]
        for p in 'xy': d['res'+p]=[bool(c[p].get('rescued')) for c in C]; d['ns'+p]=[c[p]['n_strips'] for c in C]; d['s5'+p]=[c[p]['n_sig5'] for c in C]
        z=pd.concat([pd.DataFrame(dict(e=r.a,f=r.fa)),pd.DataFrame(dict(e=r.b_,f=r.fb))]).join(d,on='e'); z['res']=z.resx|z.resy; z['m5']=np.minimum(z.s5x,z.s5y); z['mt']=np.minimum(abs(z.tx),abs(z.ty)); g=z.groupby('e').f.agg(['mean','size']); g=g[g['size']>=3]
        print(a,s,'legs found %.3f'%z.f.mean(),'| rescued share %.3f, found %.3f, not rescued found %.3f'%(z.res.mean(),z[z.res].f.mean(),z[~z.res].f.mean()),'| donors always lost %.3f, <50%% %.3f'%((g['mean']==0).mean(),(g['mean']<.5).mean()))
        print('   n_sig5 min',z.groupby(pd.cut(z.m5,[0,2,3,4,6,99])).f.agg(['mean','size']).round(2).T.to_string(header=False).replace('\n',' | '))
        print('   min |tan|',z.groupby(pd.cut(z.mt,[0,.03,.07,.12,.2,.5])).f.agg(['mean','size']).round(2).T.to_string(header=False).replace('\n',' | '))
