from lib import *
import sys
o=run
def go(lab,s,G,T1=8.8):
  for nm,y in(('walls .5-1.2',Yw(.5,1.2)),('walls .3-2',Yw(.3,2)),('bars 1-3',Yb(1,3))):
    base=[idx(HL['Li']),idx(HL['m18']),idx(HL['Mn'])]
    a=lambda h,k:idx(h,k)
    sD,sP,aD,aP=a(T1,'ded'),a(T1,'par'),a(HL['Al'],'ded'),a(HL['Al'],'par')
    f=lambda c:fit(y[s],np.stack(c,1)[s],G[s] if G is not None else None)
    p0,e0,d0,_=f([sD+sP,aD+aP]+base); p1,e1,d1,_=f([sD,sP,aD+aP]+base); p2,e2,d2,_=f([sD,sP,aD,aP]+base); p3,e3,d3,_=f([sD+sP,aD,aP]+base)
    # per pulse version: q->1
    pp=fit(y[s],np.stack([pi(T1),aD+aP]+base,1)[s],G[s] if G is not None else None)
    print(f'{lab:22s}{nm:13s} common {p0[0]:.0f}+-{e0[0]:.0f} | short ded {p1[0]:.0f}+-{e1[0]:.0f} par {p1[1]:.0f}+-{e1[1]:.0f} dDev {d0-d1:.1f} | 28Al ded {p3[1]:.0f}+-{e3[1]:.0f} par {p3[2]:.0f}+-{e3[2]:.0f} dDev {d0-d3:.1f} | all four {p2[:4].round(0)} +- {e2[:4].round(0)} dDev {d0-d2:.1f} | short per pulse instead of per proton: dDev {d0-pp[2]:.1f}',flush=True)
def pi(h): return idx(h,'one')
import lib; _l=lib.lists; lib.lists=lambda k,seed=0:(LT,np.ones(len(LT))*LQ.mean()) if k=='one' else _l(k)
go('all, per run',OK,run); go('all, 1c',OK,None); go('ordinary, per run',OK&~RND,run); go('RND',OK&RND,run)
# same with DAQ list (al28's situation)
lib.lists=lambda k,seed=0:{'log':(LT[LM],LQ[LM]),'ded':(LT[LM&(LQ>.8)],LQ[LM&(LQ>.8)]),'par':(LT[LM&(LQ<=.8)],LQ[LM&(LQ<=.8)]),'one':(LT[LM],np.ones(LM.sum()))}[k]; lib._c.clear()
go('DAQ list, no RND, 1c',OK&~RND,None); go('DAQ list, no RND, run',OK&~RND,run)
