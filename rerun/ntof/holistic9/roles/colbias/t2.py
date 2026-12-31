"""muons: residual against the SIGNED true tan, per chamber; and digitised muons/electrons"""
from cm import *
p=mup(); print(len(p)); p.to_parquet('mup.parquet')
B=np.r_[-.45,-.35,-.25,-.18,-.13,-.1,-.08,-.06,-.045,-.03,-.015,0,.015,.03,.045,.06,.08,.1,.13,.18,.25,.35,.45]
G=digi(); 
for a,o in(('A','C'),('C','A')):
    q=p[(p['rx'+o].abs()<50)&(p['ry'+o].abs()<50)&(p['ry'+a].abs()<60)&(p['rx'+a].abs()<120)]
    m=pd.read_parquet(W+f'g4_sim/muons_{a}_pass2.parquet'); m=m[m.x_ok&m.x_quality_ok&(m.tan_v.abs()<.5)]; sg=np.sign(np.corrcoef(m.x_tan_theta,m.tan_u)[0,1]); m['r']=1e3*(sg*m.x_tan_theta-m.tan_u); m=m[m.r.abs()<120]
    g=G[(G.arm==a)&(G.dom_ke_gap>3)]; r=1e3*(g.tanx-g.tan_u); g=g.assign(r=r)[r.abs()<120]
    print(a,'true tan | n data muons median, 68% | digi muons | digi electrons')
    for l,h in zip(B[:-1],B[1:]):
        x=q['rx'+a][(q.lx>=l)&(q.lx<h)]; y=m.r[(m.tan_u>=l)&(m.tan_u<h)]; z=g.r[(g.tan_u>=l)&(g.tan_u<h)]; f=lambda x:'%5d %6.1f+-%.1f %5.1f'%(len(x),np.median(x),1.25*r68(x)/np.sqrt(len(x)),r68(x)) if len(x)>10 else '-'
        print('  %6.3f..%6.3f'%(l,h),f(x),'|',f(y),'|',f(z))
