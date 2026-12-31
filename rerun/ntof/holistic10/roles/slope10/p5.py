from p4 import *
nA=dict(A=1,C=-1,D=1,B=-1)   # outward normal sign of the trigger arm along the lateral axis of the second arm
for d in (q,g): d['s1']=d.arm1.map(nA); d['cu']=d.cl2*d.s1; d['tu']=d.tl2*d.s1; d['back']=-d.ru2*d.dn2*d.s1  # where line 2 passes the capsule plane, + = towards the trigger arm
print('second line at the capsule: + = on the side of the trigger arm [mm]; side view'); B=[-200,-100,-60,-30,0,30,60,100,200]
def H(x,w,b=B): return np.histogram(x,b,weights=w)[0]
F=len(q)/g.w.sum(); print('scale',F)
for a in ('ACD','A','C','D'):
    d=q[q.arm2.isin(list(a))]; m=g[g.arm2.isin(list(a))]; print(a,B,'data',H(d.back,None),'G4 x scale of good',(H(m.back,m.w)*((d.ru2.abs()<.2).sum()/m.w[m.ru2.abs()<.2].sum())).round(1)); d2=-d.rh2*d.dn2; m2=-m.rh2*m.dn2; print('   height',H(d2,None),(H(m2,m.w)*((d.rh2.abs()<.2).sum()/m.w[m.rh2.abs()<.2].sum())).round(1))
print('by place on the second chamber (chord towards trigger arm)')
for lo,hi in ((-.45,-.15),(-.15,.15),(.15,.45)):
    d=q[q.cu.between(lo,hi)]; m=g[g.cu.between(lo,hi)]; print(lo,hi,'data',H(d.back,None),'G4',(H(m.back,m.w)*F).round(1),'n',len(d),round(m.w.sum()*F,1))
e=g; print('G4 off share by energy',e.groupby(pd.cut(e.ke2,[0,.5,1,1.5,2.5,20]),observed=True).apply(lambda x:pd.Series(dict(w=x.w.sum(),off=np.average(f(x),weights=x.w))),include_groups=False).round(2).T.to_string())
print('delay dl: good/mid/off',q.groupby(np.select([q.off,q.good],['off','good'],'mid')).dl.agg(['size','mean','sem']).round(2).T.to_string())
