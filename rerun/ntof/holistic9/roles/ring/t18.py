from t6 import *
ID=dict(D=0,B=1,A=2,C=3); N=dict(A=(0,1),C=(0,-1),D=(1,0),B=(-1,0))
# c2 is measured across the second line; its component along the trigger direction: point where line 2 crosses the plane of the trigger arm normal through the axis
def side(P,D,a1):  # coordinate along the trigger arm normal where line 2 passes the axis (second arm normal coordinate = capsule)
    n1=np.array([N[a] for a in a1],float); X=P[:,[0,2]]; d=D[:,[0,2]]; c=np.array([-12.2,-5.7]); lat=np.abs(n1); # second arm normal axis = other axis
    o=1-lat; s=((c-X)*o).sum(1)/(d*o).sum(1); Y=X+s[:,None]*d; return ((Y-c)*n1).sum(1)
w['side']=side(vec(w,'p0',2),vec(w,'d',2),w.arm1.to_numpy())
f=lambda q:(q.c1.abs()<20)&(q.doca<20)&(q.vy.abs()<45)&q.vax.between(60,150); print('data ring c1<20: trigger side',(w.side[f(w)]>0).sum(),'other side',(w.side[f(w)]<0).sum())
g=lambda q:(q.c1.abs()<20); B=[-300,-150,-100,-60,-30,0,30,60,100,150,300]
# model: sign from c2 and arms: calibrate with data convention
m['a1l']=m.t; sg={}
for l,q in w.groupby('lab'): sg[l]=np.sign(np.corrcoef(q.side,q.c2)[0,1])
m['side']=np.abs(m.c2)*np.sign(m.c2)*np.array([sg[a+'>'+b] for a,b in zip(m.t,m.a2l)])*1.05
for l in ('ACD','A','C','D','B'):
    kw,km=g(w)&w.a2l.isin(list(l)),g(m)&m.a2l.isin(list(l)); print(l,'side bins',B,'data',np.histogram(w.side[kw],B)[0].tolist(),'model',np.histogram(m.side[km],B,weights=m.w[km])[0].round(0).tolist())
kw=f(w); km=f(m); print('ring: data/model + side %d / %.1f, - side %d / %.1f'%((w.side[kw]>0).sum(),m.w[km&(m.side>0)].sum(),(w.side[kw]<0).sum(),m.w[km&(m.side<0)].sum()))
k=g(w)&(w.arm2!='B')&(w.c2.abs()>45); 
for nm,q in (('trigger side',w[k&(w.side>0)]),('other side',w[k&(w.side<0)])): print(nm,len(q),'dl %.2f+-%.2f'%(q.dl.mean(),q.dl.std()/len(q)**.5),'late>1.5',(q.dl>1.5).sum())
s['side']=0
# position on the second chamber towards / away from the trigger arm, c2>45
def pos(q,P): n1=np.array([N[a] for a in q],float); return ((P[:,[0,2]]-[-12.2,-5.7])*n1).sum(1)
w['pp']=pos(w.arm1,w[['X2','Y2','Z2']].to_numpy(float)); C=[-200,-150,-100,-50,0,50,100,150,200]
print('position on 2nd chamber, + = towards trigger arm; c1<20'); print('data |c2|<45',np.histogram(w.pp[g(w)&(w.arm2!='B')&(w.c2.abs()<45)],C)[0],'>45',np.histogram(w.pp[k],C)[0])
nA=dict(A=1,C=-1,D=1,B=-1); m['pp']=m.su*239*m.t.map(nA); km=g(m)&(m.a2l!='B'); print('model <45',np.histogram(m.pp[km&(m.c2.abs()<45)],C,weights=m.w[km&(m.c2.abs()<45)])[0].round(0),'>45',np.histogram(m.pp[km&(m.c2.abs()>45)],C,weights=m.w[km&(m.c2.abs()>45)])[0].round(0))
