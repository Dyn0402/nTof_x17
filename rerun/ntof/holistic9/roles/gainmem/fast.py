"""fast part: in-beam muons (A-C lines) against beam-off muons at the same place and angle; 12B electrons against the previous pulse, class and time in the pulse"""
import pandas as pd,numpy as np
from sept26_prelim_analysis import pass1_tracks
m=pd.read_parquet('../scout9/ac_all.parquet'); g=pd.read_parquet('../scout9/cos_tags2.csv') if 0 else pd.read_csv('../scout9/cos_tags2.csv').drop_duplicates('tag').set_index('tag')
print(m.groupby('cos').ms.describe().round(1).to_string())
G=pd.read_parquet('g.parquet',columns=['tag','event_id','arm','u','last','next','x_local','y_local','at','cos'])
m['key']=m.tag.astype(str)+'_'+m.event_id.astype(str)
for a,s in(('A','a'),('C','c')):
    z=G[G.arm==a]; z=z.assign(key=z.tag.astype(str)+'_'+z.event_id.astype(str)).drop_duplicates('key').set_index('key'); d=m.drop_duplicates('key').set_index('key').join(z[['u','last','next','x_local','y_local','at']],how='inner')
    d['l']=np.log(d['g'+s].astype(float)); th=np.hypot(d.sx,d.sy); d['c']=((d.x_local+200)//40).astype(int)*100+((d.y_local+200)//40).astype(int); d['t']=np.minimum((th/.1).astype(int),6)
    off=d.cos&(d['last']>90)&(d.next>90); beam=~d.cos&(d.ms>8)&((d.xm+14).abs()>40)
    if 'far' in d: pass
    # weights: medians per place+angle cell of the off sample, additive fit
    D=d[off|beam].copy(); D['s']=np.where(off[off|beam],'off','in'); r=D.l.copy(); o=D.s=='off'; mc=pd.Series(0.,index=D.c.unique()); mt=pd.Series(0.,index=D.t.unique())
    for _ in range(6):
        x=D.l-D.t.map(mt); mc=x[o].groupby(D.c[o]).median(); x=D.l-D.c.map(mc); mt=x[o].groupby(D.t[o]).median()
    D['r']=D.l-D.c.map(mc)-D.t.map(mt); D=D[D.r.notna()]; f=lambda z:'%+.3f+-%.3f (%d)'%(z.median(),1.25*(z.quantile(.84)-z.quantile(.16))/2/max(len(z),1)**.5,len(z)); H=D['last']/3600; o=D.s=='off'
    print(a,'off <1 h',f(D.r[o&(H<1)]),'1-4 h',f(D.r[o&(H>1)&(H<4)]),'>8 h',f(D.r[o&(H>8)]))
    b=~o; print('   in beam by ms',[(lo,f(D.r[b&(D.ms>=lo)&(D.ms<hi)])) for lo,hi in((8,15),(15,26),(26,45),(45,76))]); far=b&(D.ms>26); print('   >26 ms ded',f(D.r[far&(D.intensity_e10_a>600)]),'par',f(D.r[far&(D.intensity_e10_a<600)]))
    for th_ in ((0,3),(3,5),(5,9)): k=D.t.between(*th_); print('   angle bin',th_,'in',f(D.r[far&k]),'off<2h',f(D.r[o&(H<2)&k]))
    D.rename_axis('key').reset_index()[['key','s','u','r','last','ms','t','x_local','y_local','intensity_e10_a']].to_parquet(f'mu_{a}.parquet')
