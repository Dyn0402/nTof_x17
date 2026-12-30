"""tail.py -- R5: horizontal distance of single late own-trigger tracks from the capsule axis, data against capsule 12B (model's angle errors) + outside births (free share), arm by arm. Extra: fit of an additional wide Gaussian fraction for D."""
import sys,os; HOME6=os.getcwd(); sys.path.insert(0,'../neigh'); src=open('../neigh/f2.py').read().split("for a in 'ABCD':")[0]; os.chdir('../neigh'); exec(src); os.chdir(HOME6)
E=np.array([-200,-150,-100,-80,-60,-45,-30,-20,-10,0,10,20,30,45,60,80,100,150,200.]); d=d[(d.ms>=26)|d.off]
for a in 'ACD':
    m=d[(d.arm==a)&~d.off]; s,y=dca(m[['p0_x','p0_y','p0_z']].to_numpy(float),m[['d_x','d_y','d_z']].to_numpy(float)); (c,cy),n=simt(caps,a,8); O=0
    for k,(b,nn) in out.items(): (o,oy),z=simt(b,a); O=O+np.histogram(o,E)[0]*CW[k]*FL[k]/nn
    m0=d[(d.arm==a)&d.off]; h=np.histogram(s,E)[0]*1.; H=np.histogram(c,E)[0]*1.; H/=H.sum(); O=O/O.sum(); w=1/np.sqrt(h+(.03*h)**2+1); x,r=nnls(np.stack([H,O],1)*w[:,None],h*w); f=x[0]*H+x[1]*O
    print(a,'n',int(h.sum()),'capsule share %.3f chi2 %.0f'%(x[0]/x.sum(),r**2)); print(pd.DataFrame(dict(lo=E[:-1],data=h/h.sum(),fit=f/h.sum(),caps=x[0]*H/h.sum(),out=x[1]*O/h.sum(),ratio=h/f)).round(4).T.to_string())
