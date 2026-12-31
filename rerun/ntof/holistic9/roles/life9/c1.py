"""c1.py -- double ratio of each bar to the mean of the other seven against time, per energy range, normalised to 45-79 ms; C1 split."""
import sys; sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic4/ref4c'); import h4b,numpy as np; B=h4b.B
TT=[20,22,24,26,28,30,33,36,40,45,52,60,79]; N=['A1','A2','B1','B2','C1','C2','D1','D2']; ES=((3.3,4.5),(4.5,5.9),(5.9,7.5),(7.5,8.5),(8.5,10.),(10.,13.))
CS=np.ones(8); CS2=CS.copy(); CS2[4]=1.35
def net(i,E,runs=None,cls=(0,1),cs=CS):
    n=[];v=[]
    for a,b in zip(TT[:-1],TT[1:]):
        D=B.data(E=E,t=(a,b),runs=runs,bars=[i],cls=cls,cosscale=cs); w=b-a; n.append((D['n']-D['acc']).sum()-D['cos']*w); v.append(max(D['n'].sum(),1))
    return np.array(n),np.array(v)
def ratio(i,E,ref=None,**k):
    ref=[j for j in range(8) if j not in(i,4)] if ref is None else ref; a,va=net(i,E,**k); s=0;vs=0
    for j in ref: b,vb=net(j,E,**k); s=s+b; vs=vs+vb
    r=a/s; e=r*np.sqrt(va/a**2+vs/s**2); m=(a[8:].sum()/s[8:].sum()); em=m*np.sqrt(va[8:].sum()/a[8:].sum()**2+vs[8:].sum()/s[8:].sum()**2); w=1/e**2; mm=(r*w).sum()/w.sum(); return r/mm-1,e/mm,((r-mm)**2*w).sum()
if __name__=='__main__':
    print('t',TT)
    for i in range(8): print(N[i],'chi2/11 of flat ratio per range',[round(ratio(i,E)[2],0) for E in ES])
    for E in ES: r,e,c=ratio(4,E); print('C1',E,(100*r).round(1),'+-',(100*e).round(1))
    R=B.RUN; 
    for E in((5.9,7.5),(7.5,8.5),(8.5,13.)):
        for l,k in(('par',dict(cls=(0,))),('ded',dict(cls=(1,))),('<564',dict(runs=R<224564)),('564-600',dict(runs=(R>=224564)&(R<224600))),('600-640',dict(runs=(R>=224600)&(R<224640))),('>=640',dict(runs=R>=224640))): r,e,c=ratio(4,E,**k); print('C1',E,l,(100*r).round(0),'+-',(100*e).round(0),round(c,1))
