"""un3.py -- properties of the trackless, non-12B single-arm triggers at 9-14 ms (12B + cosmics removed with the 45-74 ms sample scaled by exp(-t/29.14)), against tracked triggers and 12B"""
from un2 import *
def part(k,lo,hi):
    r,e=R(k); d=np.diff(E); m=(E[:-1]>=lo)&(E[1:]<=hi); q=(r[m]*d[m,None]).sum(0)/d[m].sum(); eq=np.sqrt(((e[m]*d[m,None])**2).sum(0))/d[m].sum(); l=E[:-1]>=45; ql=(r[l]*d[l,None]).sum(0)/d[l].sum(); s=((D*d)[m].sum()/d[m].sum())/((D*d)[l].sum()/d[l].sum()); return q-s*ql,eq,ql
f=lambda h:(h/h.sum()*100).round(1)
def med(h,w): c=np.cumsum(np.clip(h,0,None)); return [round(float(np.interp(q*c[-1],c,(np.arange(len(h))+1)*w)),2) for q in(.25,.5,.75,.9)]
if __name__=='__main__':
    for a in 'ABCD':
        print('==',a)
        for l,s,t in (('trackless 9-14',0,0),('tracked 9-14',1,0),('trackless late',0,1),('tracked late',1,1)):
            g=part(f'{a}|{s}|g',9,14)[2 if t else 0]; g=g.reshape(4,2); P_=part(f'{a}|{s}|P',9,14)[2 if t else 0]; W_=part(f'{a}|{s}|W',9,14)[2 if t else 0]; dt_=part(f'{a}|{s}|dt',9,14)[2 if t else 0]; ns=part(f'{a}|{s}|ns',9,14)[2 if t else 0]
            print(f'{l:15s} rate {g.sum():7.1f} group',f(g.sum(1)),'bar',f(g.sum(0)),'P MeV q',med(P_,.5),'W/MIP q',np.round(np.array(med(W_,.05))/.4751,2),'W>1.6MIP %.1f'%(100*W_[16:].sum()/W_.sum()),'P>7.7 %.2f'%(100*P_[16:].sum()/P_.sum()),'dt med/rms %.1f'%((np.arange(80)-39.5)*dt_/dt_.sum()).sum(),'%.1f'%np.sqrt(((np.arange(80)-39.5)**2*dt_/dt_.sum()).sum()-(((np.arange(80)-39.5)*dt_/dt_.sum()).sum())**2),'strips 0:%.0f <5:%.0f'%(100*ns[:2].sum()/ns.sum(),100*ns[2:4].sum()/ns.sum()))
