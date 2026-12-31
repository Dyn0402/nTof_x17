import sys; sys.path.insert(0,'../refpair9'); import os; _h=os.getcwd(); os.chdir('../refpair9'); from a2 import *; os.chdir(_h)
pd.set_option('display.width',220)
def DC(P,D): n=np.cross(D,AX); n/=np.linalg.norm(n,axis=1)[:,None]; return ((P-CAP)*n).sum(1)
def HC(P,D): a=P-CAP; b=D@AX; s=((a@AX)*b-(a*D).sum(1))/np.maximum(1-b*b,1e-6); return a[:,1]+s*D[:,1]
def data():
    w=pd.read_parquet('../refpair9/mine.parquet'); o=add(w); o.index=w.index; w['gr']=cut(o)
    for i in '12': P,D=vec(w,'p0',int(i)),vec(w,'d',int(i)); w['c'+i]=DC(P,D); w['h'+i]=HC(P,D)
    return w
def model():
    m=pd.read_parquet('mod.parquet'); m['a2l']=np.where(m.t==m.pair.str[0],m.pair.str[1],m.pair.str[0]); return m
def cx():
    s=pd.read_parquet('../bigangle/cx.parquet'); s=s[(s.m1<.5)&(s.m2<.5)].copy()
    V=[]
    for i in '12':
        P=s[[f'g{x}{i}' for x in 'xyz']].to_numpy(float); D=s[[f'p{x}{i}' for x in 'xyz']].to_numpy(float); D/=np.linalg.norm(D,axis=1)[:,None]; D+=rng.normal(0,.02,D.shape); D/=np.linalg.norm(D,axis=1)[:,None]; D*=np.where((D*P)[:,[0,2]].sum(1)<0,-1,1)[:,None]; V+=[P,D]; s['c'+i]=DC(P,D); s['h'+i]=HC(P,D)
    do,vax,VV,_,_=lines(*V); s['doca']=do; s['vax']=vax; s['vy']=VV[:,1]-CAP[1]; s['w']=s.n; s['a2l']=s.lab.str[-1]; s['a1l']=s.lab.str[0]; return s
if __name__=='__main__':
    w,m,s=data(),model(),cx(); w['vy']=w.Vy+35; w=w[~w.gr]
    B=[0,10,20,30,45,60,80,100,150,250]
    print('all pairs without cuts: data',len(w),'model %.0f counters %.0f'%(m.w.sum(),s.w.sum()))
    for nm,k in (('trigger c1<20, no other cut',lambda q:q.c1.abs()<20),('trigger c1<20, |h2-h1|<45 and h<60',lambda q:(q.c1.abs()<20)&((q.h1-q.h2).abs()<45)&(q.h1.abs()<60)),('c1<20, doca<20,|vy|<45',lambda q:(q.c1.abs()<20)&(q.doca<20)&(q.vy.abs()<45)),('trigger c1 20-45',lambda q:q.c1.abs().between(20,45)),('trigger >45',lambda q:q.c1.abs()>45)):
        print(nm); f=lambda q,W: np.histogram(q.c2.abs()[k(q)],B,weights=W[k(q)])[0]
        d,a,b=f(w,w.dl*0+1),f(m,m.w),f(s,s.w); print(pd.DataFrame(dict(bin=B[:-1],data=d,cap=a.round(1),cnt=b.round(1),ratio=(d/(a+b)).round(2),err=(np.sqrt(d)/(a+b)).round(2))).T.to_string(header=False)); print('sum',d.sum(),a.sum().round(1),b.sum().round(1))
    k=lambda q:q.c1.abs()<20
    print('by second arm, c1<20, no cut: |c2| <20,20-45,45-100,100-250')
    for l in 'ABCD':
        g=[0,20,45,100,250]; d=np.histogram(w.c2.abs()[k(w)&(w.arm2==l)],g)[0]; a=np.histogram(m.c2.abs()[k(m)&(m.a2l==l)],g,weights=m.w[k(m)&(m.a2l==l)])[0]; b=np.histogram(s.c2.abs()[k(s)&(s.a2l==l)],g,weights=s.w[k(s)&(s.a2l==l)])[0]; print(l,d,a.round(1),b.round(1),'ratio',(d/(a+b)).round(2))
    print('rings with trigger c1<20')
    for a,b in ((0,20),(20,60),(60,150),(150,350)):
        z=lambda q:(q.doca<20)&(q.vy.abs()<45)&(q.vax>=a)&(q.vax<b)
        for c0,c9 in ((0,20),(20,45),(45,999)): u=lambda q:z(q)&(q.c1.abs()>=c0)&(q.c1.abs()<c9); print(a,b,'c1',c0,c9,'data',u(w).sum(),'cap %.1f cnt %.1f'%(m.w[u(m)].sum(),s.w[u(s)].sum()))
    q=m[m.kind=='b12']; q=q.assign(born=np.where(np.hypot(q.ox+12.2,q.oz+5.7)<60,'cap','else')); print('origin by ring (12B)'); z=(q.doca<20)&(q.vy.abs()<45); print(q[z].groupby([pd.cut(q.vax[z],[0,20,60,150,350]),'born'],observed=False).w.sum().unstack().round(2)); print('no cut',q.groupby('born').w.sum()); print(q[q.born=='else'].groupby(['ov','op2']).w.sum().sort_values(ascending=False).head(12)); z&=q.vax.between(60,150); print('ke2 quantiles ring / near', q.ke2[z].describe()[['25%','50%','75%']].tolist(),q.ke2[q.vax<60].describe()[['25%','50%','75%']].tolist())
