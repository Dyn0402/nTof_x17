"""img1.py -- capture tracks (4-14 ms, in time, sideband and late part removed, capsule removed with the late 12B image scaled to |px|<25) of A, C: images at planes at distance d from the strips; expectation of uncorrelated position and angle from mixing"""
import os,numpy as np,pandas as pd; from data1 import *; import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
d=tracks(); d=d[d.trig_this_arm]; it=d.t_arr_ns.between(T1,T2); sb=d.t_arr_ns.between(S1,S2); R=(T2-T1)/(S2-S1); S={}
O=pd.read_csv(ME+'data1.csv')
def sample(a,lo=4,hi=14):
    """rows with signed weights (capture part), and late rows"""
    q=d[(d.arm==a)]; L=[]; late=0.; P=0.
    for c in('ded','par'):
        if c=='ded' and lo<8: l0=8
        else: l0=lo
        m=(q.ded==(c=='ded'))&q.ms.between(l0,hi); i,s=it[q.index],sb[q.index]; L+=[q[m&i].assign(s=1.),q[m&s].assign(s=-R)]; o=O[(O.arm==a)&(O.cls==c)&(O.lo>=l0)&(O.hi<=hi)]; late+=((o.late)*(o.hi-o.lo)).sum()*prot(a,c)
    l=q[q.ms.between(34,74)&it[q.index]]; L.append(l.assign(s=-late/l.w.sum())); x=pd.concat(L); x['W']=x.w*x.s; return x,l
if __name__=='__main__':
    f,ax=plt.subplots(4,6,figsize=(22,14))
    for ia,a in enumerate('AC'):
        x,l=sample(a); x=x[['x_local','y_local','tanx','tany','px','W']]; on=x.px.abs()<25; onl=l.px.abs()<25; sidebg=lambda g,w:(w[(g.px.abs()>40)&(g.px.abs()<65)].sum()); al=(x.W[on].sum()-sidebg(x,x.W))/(l.w[onl].sum()-sidebg(l,l.w)); print(a,'captures all',x.W.sum(),'capsule scale',al,'capsule part',al*l.w.sum())
        y=pd.concat([x,l[['x_local','y_local','tanx','tany','px']].assign(W=-al*l.w)]); S[a]=y
        r=np.random.default_rng(0)
        for j,D_ in enumerate((60,120,180,239.6,330,480)):
            X,Y=y.x_local-D_*y.tanx,y.y_local-D_*y.tany; B=np.arange(-300,301,20.); h=np.histogram2d(X,Y,(B,B),weights=y.W)[0]; v=np.histogram2d(X,Y,(B,B),weights=y.W**2)[0]
            # mixing: position grid (20 mm) x angle grid
            PB=np.arange(-220,221,20.); TB=np.arange(-.5,.501,.05); H4=[np.histogramdd(y[['x_local','y_local']].to_numpy(),(PB,PB),weights=y.W)[0],np.histogramdd(y[['tanx','tany']].to_numpy(),(TB,TB),weights=y.W)[0]]; pc,tc=(PB[1:]+PB[:-1])/2,(TB[1:]+TB[:-1])/2; k=np.meshgrid(np.arange(22),np.arange(22),np.arange(20),np.arange(20),indexing='ij'); w=(H4[0][k[0],k[1]]*H4[1][k[2],k[3]]).ravel()/y.W.sum(); mx=np.histogram2d((pc[k[0]]-D_*tc[k[2]]).ravel()+r.uniform(-15,15,w.size),(pc[k[1]]-D_*tc[k[3]]).ravel()+r.uniform(-15,15,w.size),(B,B),weights=w)[0]
            for row,z in((0,h),(1,(h-mx)/np.sqrt(v+1))):
                p=ax[2*ia+row,j]; im=p.pcolormesh(B,B,z.T,cmap='viridis' if row==0 else 'RdBu_r',**({} if row==0 else dict(vmin=-15,vmax=15))); plt.colorbar(im,ax=p); p.set_title(f'{a} d={D_:.0f} '+('counts' if row==0 else '(h-mix)/err'),fontsize=9)
    f.tight_layout(); f.savefig(ME+'fig/img1.png',dpi=60)
