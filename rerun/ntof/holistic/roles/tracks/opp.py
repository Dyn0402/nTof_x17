"""opp.py -- does the line of a track in A (C), extended inwards, find a collinear track in the opposite chamber?  Far and near tracks of the beam, by time, and beam-off cosmics.  Efficiency reference = cosmics."""
import numpy as np,pandas as pd
F={a:pd.read_parquet(f'cache/far_{a}.parquet') for a in 'AC'}
W={'A':239.6,'C':-239.6}
rows=[]
for a,b in (('A','C'),('C','A')):
    t,o=F[a],F[b]; m=t[(t.cosmic)|(t.ms>=25)].copy(); k=(W[b]-m.p0_z)/m.d_z; m['xo']=m.p0_x+k*m.d_x; m['yo']=m.p0_y+k*m.d_y; m=m[(m.xo.abs()<150)&(m.yo.abs()<130)]
    m['key']=m.tag+'/'+m.ev.astype(str); o=o[(o.cosmic)|(o.ms>=25)]; o=o.assign(key=o.tag+'/'+o.ev.astype(str)).drop_duplicates('key').set_index('key')
    j=o.reindex(m.key); m['dx']=j.p0_x.to_numpy()-m.xo.to_numpy(); m['dy']=j.p0_y.to_numpy()-m.yo.to_numpy(); m['any']=np.isfinite(m.dx); m['col']=(m.dx.abs()<60)&(m.dy.abs()<60)
    m['wo']=m['wall_'+a]
    for n,z in (('cosmic, far',m[m.cosmic&(m.s.abs()>60)]),('cosmic, near',m[m.cosmic&(m.s.abs()<30)]),('beam far',m[~m.cosmic&(m.s.abs()>60)]),('beam 30-60',m[~m.cosmic&m.s.abs().between(30,60)]),('beam near',m[~m.cosmic&(m.s.abs()<30)])):
        p=z.col.mean(); rows.append(dict(arm=a,opp=b,sample=n,lines_through_opposite=len(z),collinear=p,err=(p*(1-p)/len(z))**.5,any_track=z['any'].mean()))
    c=m[m.col]; 
R=pd.DataFrame(rows); R.to_csv('opposite.csv',index=False); print(R.round(5).to_string())
