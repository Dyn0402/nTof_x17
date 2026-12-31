from cm import *
S=pd.read_parquet(H8+'pointing/sim.parquet'); S=S[(S.tur.abs()<.5)&(S.tvr.abs()<.5)&S.smp.isin(['pubd_1','B2_1'])]; S['u']=S.xm-239.6*S.tur if 0 else S.s*np.sqrt(1+S.tu**2)
G=digi(); G=G[(G.tanx.abs()<.5)&(G.tan_v.abs()<.5)&(G.dom_ke_gap>2.5)]
E=pd.read_parquet(H8+'refpoint/ej.parquet')
for a in 'ACD':
    d=el(a); c=np.median(d.u[(d.u+13).abs()<60]); d=d[(d.u-c).abs()<60]; s=S[S.a==a]; cs=np.median(s.u); s=s[(s.u-cs).abs()<60]; g=G[G.arm==a]; cg=np.median(g.u) if len(g) else 0; g=g[(g.u-cg).abs()<60]
    print(a,'n',len(d),'centres data %.1f sim %.1f digi %.1f'%(c,cs,cg),len(g)); print('  x | n | data (even, odd) width | undig | digi +- | digi true | digi - own truth +-')
    O=[]
    for lo in range(-150,150,10):
        z=d[(d.x_local>=lo)&(d.x_local<lo+10)]; q=s[(s.xm>=lo)&(s.xm<lo+10)]; h=g[(g.x_local>=lo)&(g.x_local<lo+10)]
        if len(z)<2000: continue
        m=lambda x: np.median(x) if len(x)>10 else np.nan
        e=lambda x: 1.25*r68(x)/np.sqrt(len(x)) if len(x)>10 else np.nan
        dd=(h.u-h.ut); r=(lo,len(z),m(z.u)-c,m(z.u[z.blk==0])-c,m(z.u[z.blk==1])-c,r68(z.u),m(q.u)-cs,r68(q.u),len(h),m(h.u)-cg,e(h.u),m(h.ut)-cg,m(dd),e(dd)); O.append((a,)+r); print('  %4d %6d %6.1f (%5.1f %5.1f) %5.1f | %6.1f %5.1f | %4d %6.1f+-%.1f | %6.1f | %5.1f+-%.1f'%r)
    O=pd.DataFrame(O,columns='arm lo n data even odd w und wund ng digi edigi digitrue shift eshift'.split()); vv=lambda x,w: np.average((x-np.average(x,weights=w))**2,weights=w)
    print('  var of medians (5 mm2 noise free): data %.1f undig %.1f diff %.1f digi %.1f'%(vv(O.data,O.n),vv(O.und,O.n),vv(O.data-O.und,O.n),vv(O.digi.fillna(0),O.n)-np.average(O.edigi.fillna(0)**2,weights=O.n)))
    O.to_csv(f't1_{a}.csv',index=False)
