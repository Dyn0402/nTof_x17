from cm import *
from rerun.ntof.stage3 import spline_map as SM
M=SM.load(W+'eos_calib/angle_map.json'); p=pd.read_parquet('mup.parquet')
for k,(a,o) in enumerate((('A','C'),('C','A'),('D',None))):
    d=el(a); c=np.median(d.u[(d.u-np.median(d.u)).abs()<60]); cn=np.median(d.un[(d.un-np.median(d.u)).abs()<60]); 
    if o:
        q=p[(p['rx'+o].abs()<50)&(p['ry'+o].abs()<50)&(p['ry'+a].abs()<60)&(p['rx'+a].abs()<150)]; q=q.assign(xl=q['x_local'+a],yl=q['y_local'+a],r=q['rx'+a]); q['rn']=q.r+1e3*(q['tanx_nomap'+a]-q['tanx'+a]); q['ok']=q.lx.abs()<.2
    print(a,'c',c,cn,'| x | n | el with map, no map, own map shift mm | width | muons n r(map) r(nomap) mrad, |tan|<.2 r(map) | map a_x mean mrad s_x')
    S=pd.read_parquet(H8+'pointing/sim.parquet'); S=S[(S.a==a)&(S.tur.abs()<.5)&(S.tvr.abs()<.5)&S.smp.isin(['pubd_1','B2_1'])]; S['u']=S.xm-D0[a]*S.tur; cs=S.u.median(); S=S[(S.u-cs).abs()<60]
    st=5
    for lo in np.arange(-135,140,st):
        z=d[(d.x_local>=lo)&(d.x_local<lo+st)]; zz=z[(z.u-c).abs()<60]; zn=z[(z.un-cn).abs()<60]
        if len(zz)<300: continue
        yy=zz.y_local.sample(min(len(zz),3000),random_state=1).to_numpy(); ax,ay,sx,sy=SM.fields(M,a,np.full(len(yy),lo+st/2),yy); si=S.u[(S.xm>=lo)&(S.xm<lo+st)]
        t='  %5d %6d | %6.1f %6.1f | %5.1f | sim %5.1f %5.1f'%(lo,len(zz),zz.u.median()-c,zn.un.median()-cn,r68(zz.u),si.median()-cs,r68(si))
        if o:
            m=q[(q.xl>=lo)&(q.xl<lo+st)]; mk=m[m.ok]; t+=' | %4d %6.1f+-%.1f %6.1f | %4d %6.1f+-%.1f'%(len(m),m.r.median(),1.25*r68(m.r)/max(len(m),1)**.5,m.rn.median(),len(mk),mk.r.median(),1.25*r68(mk.r)/max(len(mk),1)**.5)
        print(t+' | a %6.1f s %6.3f'%(1e3*ax.mean(),sx.mean()))
