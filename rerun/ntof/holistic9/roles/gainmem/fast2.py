import pandas as pd,numpy as np
m=pd.read_parquet('../scout9/ac_all.parquet'); m['key']=m.tag.astype(str)+'_'+m.event_id.astype(str); m=m.drop_duplicates('key').set_index('key')
print('beam-off plastics known',m[m.cos].plastic_mv_this_arm_a.notna().mean(),'nonzero',(m[m.cos].plastic_mv_this_arm_a>0).mean(), 'in beam nonzero',(m[~m.cos].plastic_mv_this_arm_a>0).mean())
f=lambda z:'%+.3f+-%.3f (%d)'%(z.median(),1.25*(z.quantile(.84)-z.quantile(.16))/2/max(len(z),1)**.5,len(z)) if len(z)>9 else len(z)
for a,s in(('A','a'),('C','c')):
    D=pd.read_parquet(f'mu_{a}.parquet').set_index('key'); D=D.join(m[['plastic_mv_this_arm_a','plastic_mv_this_arm_c','wall_mv_this_arm_a','wall_mv_this_arm_c','sy','sx','trig_A_a','trig_C_a']]); D['mn']=D[['plastic_mv_this_arm_a','plastic_mv_this_arm_c']].min(axis=1); b=(D.s=='in')&(D.ms>26)
    for lo,hi in((-1,5),(5,40),(40,60),(60,90),(90,1e9)): k=b&(D.mn>lo)&(D.mn<=hi); print(a,'min plastic',lo,hi,f(D.r[k]),'steep |sy|>.3',f(D.r[k&(D.sy.abs()>.3)]))
    k=b&(D.mn>60); print('  >60: ded',f(D.r[k&(D.intensity_e10_a>600)]),'par',f(D.r[k&(D.intensity_e10_a<600)]),'26-45',f(D.r[k&(D.ms<45)]),'45-76',f(D.r[k&(D.ms>=45)]),'8-26 ms',f(D.r[(D.s=='in')&(D.ms>8)&(D.ms<26)&(D.mn>60)]))
# 12B electrons: own intensity, previous pulse
r=pd.read_parquet('r.parquet'); r=r[r.smp=='on']; P=pd.read_parquet('pulses.parquet'); T=P.unix_ts.values; I=P.intensity_e10.values
j=np.searchsorted(T,r.u.values+.83-.25); j=np.clip(j,2,len(T)-1); ok=np.abs(T[j]-r.u.values-.83)<.3; r=r[ok]; j=j[ok]; print('matched',ok.mean())
r['gap']=T[j]-T[j-1]; r['Ip']=I[j-1]; r['bin']=(r.u//1200).astype(int); r['r2']=r.r-r.groupby(['arm','bin']).r.transform('median'); r['ms']=r.t_since_flash_ns/1e6
for a in 'ACD':
    d=r[r.arm==a]; print(a,'ded',f(d.r2[d.intensity_e10>600]),'par',f(d.r2[d.intensity_e10<600]))
    for c,q in(('par',d[d.intensity_e10<600]),('ded',d[d.intensity_e10>600])): print('   ',c,'gap to previous pulse',[(x,f(q.r2[(q.gap>=x)&(q.gap<y)])) for x,y in((1,1.5),(1.5,3),(3,5),(5,9),(9,60))])
    print('    by ms',[(x,f(d.r2[(d.ms>=x)&(d.ms<y)])) for x,y in((26,35),(35,45),(45,60),(60,76))])
