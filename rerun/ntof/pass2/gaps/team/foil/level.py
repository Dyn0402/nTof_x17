"""level.py -- the matched-area difference with its systematics: exponent 1/(1+b), closure of the map on the line sample, where the samples sit, extrapolation over dead cells; pre/post 27 July access"""
from fl import *; import map2,bmap,gap_lines as GL
F=np.arange(-200,201,50.)
def cells(D,G,minn):
    T=np.full((8,8),np.nan); N=np.zeros((8,8)); i,j=np.digitize(D['v'],F)-1,np.digitize(D['u'],F)-1
    for y in range(8):
        for x in range(8):
            k=(i==y)&(j==x); N[y,x]=k.sum()
            if k.sum()<minn: continue
            t=[G.fit(np.median(D[p][k],0))[1] for p in 'XY']
            if abs(t[0]-t[1])<120 and 450<np.mean(t)<1450: T[y,x]=np.mean(t)
    return T,N
d=map2.ev('D'); G=fitter('D'); vr=d['v_fit']/d['v_fit'].mean(); Tn,Nn=cells(d,G,60); L=GL.load('D')
P=np.concatenate([np.c_[L[p]['v'],L[p]['u']] for p in 'xy']); w=np.histogram2d(P[:,0],P[:,1],[F,F])[0]
b,_=bmap.ev(bmap.B/'long_run/mx17_7/col.npz'); Gb=fitter('D',32); Tb,Nb=cells(b,Gb,25)
k=np.isfinite(Tn)&np.isfinite(Tb); W=lambda M,q:np.nansum(np.where(np.isfinite(M),M*q,0))/np.sum(np.where(np.isfinite(M),q,0))
u0=np.arange(8)[None,:]<4; wb=np.where(u0,Nb,0)
print('T on the line sample from the map %.0f (direct 855)  bench x<0 from map %.0f (direct 783)'%(W(Tn,w),W(Tb,wb)))
for a in (.51,.63,.7):
    tn=W(Tn**a,w)**(1/a); tb=W(Tb**a,wb)**(1/a); gn=26.1*(Tn/tn)**a; gb=30.0*(Tb/tb)**a; D=(gn-gb)[k]
    same=lambda q:'%.2f'%(W(np.where(k,gn,np.nan),q)-W(np.where(k,gb,np.nan),q))
    print('exponent',a,'uniform common area %.2f'%D.mean(),'weighted as lines',same(w),'as bench x<0',same(wb),'| x<0 %.2f x>50 %.2f'%(D[np.broadcast_to(u0,k.shape)[k]].mean(),D[~np.broadcast_to(u0,k.shape)[k]].mean()),'n_TOF uniform mean %.2f'%np.nanmean(gn),'bench %.2f'%np.nanmean(gb))
print('access of 27 July: D halves, T/v-scaled'); rng=np.random.default_rng(0)
for lab,s in (('run 80',d['run']==80),('83-91',(d['run']>80)&(d['run']<92)),('93-119',(d['run']>92)&(d['run']<120)),('121-146',(d['run']>120)&(d['run']<147)),('149',d['run']==149),('151+',d['run']>150)):
    r=[]
    for a0,a1 in ((-110,-40),(-30,0),(50,125)):
        q=np.flatnonzero(s&(d['u']>a0)&(d['u']<a1)); f=lambda i:np.mean([G.fit(np.median(d[p][i],0))[1] for p in 'XY']); r+=[len(q),f(q),np.std([f(rng.choice(q,len(q))) for _ in range(15)])]
    print(lab,'n,T,err for x -110..-40 | -30..0 | 50..125:',np.round(r).astype(int),'ratio right/left %.3f +- %.3f'%(r[7]/r[1],r[7]/r[1]*np.hypot(r[8]/r[7],r[2]/r[1])))
