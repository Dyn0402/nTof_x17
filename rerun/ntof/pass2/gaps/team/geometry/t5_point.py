from bdlib import *
f=W/'ntof_pass2/d239/map/late_tracks_train.parquet'; T=pd.read_parquet(f,columns=['arm','x_local','y_local','d_x','d_y','d_z','p0_x','p0_y','p0_z','t_since_flash_ns','wall_D']); T=T[T.t_since_flash_ns>25e6]
def core(r):
    """centre of the narrow peak: iterated mean in +-0.05 from the histogram mode"""
    h,e=np.histogram(r,np.arange(-.4,.4001,.01)); s=np.convolve(h,np.ones(5),'same'); c=e[np.argmax(s)]+.005
    for _ in range(8): m=np.abs(r-c)<.05; c=r[m].mean()
    return c,.05/np.sqrt(3)/np.sqrt(m.sum())
rng=np.random.default_rng(0)
for arm,n,i in (('A','z','x'),('C','z','x'),('D','x','z')):
    q=T[T.arm==arm]; q=q[q.wall_D.fillna(False).astype(bool)] if arm=='D' else q
    if len(q)>300000: q=q.sample(300000,random_state=1)
    src={'x':-10.9,'z':-4.5}; e=((q[f'p0_{i}']-src[i])/(q[f'p0_{n}']-src[n])).to_numpy(); s=(q[f'd_{i}']/q[f'd_{n}']).to_numpy(); u=q.x_local.to_numpy()
    for win,lab in (((.0,.45),'|e|<.45'),((.18,.44),'.18-.44')):
        for side,c in (('all',np.ones(len(q),bool)),('x<0',u<0),('x>0',u>0)):
            X=[];Y=[];E=[]
            for lo in np.arange(-.44,.44,.04):
                m=c&(e>=lo)&(e<lo+.04)&(max(abs(lo),abs(lo+.04))<=win[1]+.001)&(min(abs(lo),abs(lo+.04))>=win[0]-.001)&(np.abs(q.y_local.to_numpy())<125)
                if m.sum()<300: continue
                a,b=core(s[m]-e[m]); X.append(e[m].mean()); Y.append(a+e[m].mean()); E.append(max(b,.002))
            X,Y,E=map(np.array,(X,Y,E)); 
            if len(X)<3: continue
            p,cv=np.polyfit(X,Y,1,w=1/E,cov='unscaled'); ch=np.sum(((Y-np.polyval(p,X))/E)**2)/(len(X)-2); print(arm,lab,side,'n',len(q),'slope/pointing %.3f +- %.3f'%(p[0],np.sqrt(cv[0,0]*max(ch,1))),'offset %.3f'%p[1],'chi2/dof %.1f'%ch)
