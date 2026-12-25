from fit2 import *; from fit3 import comp; import warnings
def runs(rs,B=B):
    h=s=0;Q=nb=0; arm=[]
    for r in rs:
        P,dt,bl,q=prep(r); T=trig(P,dt=dt); S=trig(P,dt=dt,shift=150.); h=h+np.stack([np.histogram(T['t'][T['a']==a],B)[0] for a in range(4)]); s=s+np.stack([np.histogram(S['t'][S['a']==a],B)[0] for a in range(4)]); Q+=q.sum(); nb+=len(bl)
        print(r,'Q',round(q.sum()),'per arm 3-12 ms',(np.stack([((T['a']==a)&(T['t']>3)&(T['t']<12)).sum() for a in range(4)])/q.sum()).round(1))
    return h-s,np.sqrt(h+s+1),Q,nb
if __name__=='__main__':
    X=np.array([1,2,3,4,6,8,10,12,15,17.5,20.]); a=runs([224451,224452,224453],X); b=runs([224456,224457,224467],X)
    for i in(None,0,1,2,3):
        f=lambda z:(z[0].sum(0) if i is None else z[0][i])/z[2]; g=lambda z:((z[1]**2).sum(0)**.5 if i is None else z[1][i])/z[2]
        r=f(a)/f(b); print('all' if i is None else ARM[i],'B4C/3He',r.round(3),'+-',(r*np.hypot(g(a)/f(a),g(b)/f(b))).round(3))
    Bf=B[B<=20.01]
    for lab,rs in(('B4C',[224451,224452,224453]),('3He',[224456,224457,224467])):
        h,e,Q,nb=runs(rs,Bf); y=h.sum(0)/Q; er=np.sqrt((e**2).sum(0)/Q**2+(.02*y)**2); yy=(np.r_[y,np.zeros(len(B)-len(Bf))],np.r_[er,np.full(len(B)-len(Bf),1e9)])
        for lo in(1,2): 
            for sp in([(.5,0.),(0.,0.),(0.,.268)],[(.5,0.),(0.,.064),(0.,.268)]): print(lab,end=' '); comp(sp,lo,yy=yy)
