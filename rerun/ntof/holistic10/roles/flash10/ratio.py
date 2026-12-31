"""ratio.py -- real gas charge between .1 and 100 ms (false 36Ar out; the 478 keV photons of boron apart) per plastic pulse of 1-8 MeV, from the room runs, times the MEASURED pulses. Later than 100 ms = activation, listed apart. Per 8.5e12 p and chamber. -> ratio.json"""
import json,uproot,numpy as np,pandas as pd
from late import D,FL,B
runs=[l.split() for l in open('gas/runs.txt')]; O={}; F=8.5/7
a478=(D.kind==2)&(D.Z==5); L=(D.t>=.099)&(D.t<99)
def S(m): return D[m].e.sum()/4,np.sqrt(D[m].v.sum())/4
Q=[S(L&~a478&(D.g==g)) for g in 'nbh']; H=[];VH=[]
for g in 'nbh':
    h=v=0
    for t,n,*_ in runs:
        a,k=t.split('_')
        if a!=g: continue
        w=FL[k]/int(n)*F; c=uproot.open(f'gas/{t}_clu.root')['clu'].arrays(['p','t'],library='np'); m=(c['t']/1e6>=.1)&(c['t']/1e6<79); x=((c['p'][m]>1)&(c['p'][m]<8)).sum(); h+=w*x/4; v+=w*w*x/16
    H.append(h);VH.append(v)
R=[q[0]/h for q,h in zip(Q,H)]; eR=[r*np.sqrt((q[1]/q[0])**2+v/h**2) for r,q,h,v in zip(R,Q,H,VH)]; w=1/np.array(eR)**2; pooled=sum(q[0] for q in Q)/sum(H); ep=pooled*np.sqrt(sum(q[1]**2 for q in Q)/sum(q[0] for q in Q)**2+sum(VH)/sum(H)**2)
print('electrons in the gas per plastic pulse: none, b4c (without 478), he',np.round(R),np.round(eR),'pooled %.0f +- %.0f'%(pooled,ep))
for i,(g,tg) in enumerate(zip('nbh',('none','b4c','he'))):
    b=B[B.target==('he_prod' if g=='h' else tg)]; ok=b.t1<=(79 if g=='h' else 20); g1=b.t0>=1; p=F*(b.data[ok].sum()+b.g4[~ok].sum()); p1=F*(b.data[ok&g1].sum()+b.g4[~ok&g1].sum()); q4=S(L&a478&(D.g==g)); q41=S(L&a478&(D.g==g)&(D.t>=.99)); act=S((D.g==g)&(D.t>=99))
    o=dict(pulses_data=p,pulses_data_gt1ms=p1,pulses_g4=F*b.g4.sum(),g4_other=Q[i][0]/1e6,g4_other_err=Q[i][1]/1e6,g4_478=q4[0]/1e6,g4_478_err=q4[1]/1e6,data_other=p*pooled/1e6,data_other_err=p*ep/1e6,data_other_gt1ms=p1*pooled/1e6,data_478=.8*q4[0]/1e6,data_478_gt1ms=.8*q41[0]/1e6,activation_g4=act[0]/1e6,activation_err=act[1]/1e6)
    O[tg]={k:float(v) for k,v in o.items()}; print(tg,{k:round(v,2) for k,v in O[tg].items()})
O['pooled']=[pooled,ep]; json.dump(O,open('ratio.json','w'),indent=1)
