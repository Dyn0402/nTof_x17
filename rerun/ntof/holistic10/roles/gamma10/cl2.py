"""closure for the beam decade that the points come from (.001-2 eV): 11.4 list at the points, normalised to the thermal captures, against the raw thermal clusters of ROOM1231"""
import src,ana; from ana import *; from cl0 import room
import cl0
_t=src.tally
def tl(f):
    t=pd.read_parquet(C+f+'_tal.parquet'); return t
C=src.C
src.tally=lambda f:(lambda t:t[t.lo<.01])(_t(f))
import cl0
def roomth(f,per):
    x=np.load(C+f+'.npz'); lo=x['lo']; d=room(f,per); return d[lo[d.id.to_numpy()]<.01]
out=[]
for tg in('3he','none'):
    t=_t(src.SET[tg][1]); print(tg,'thermal share of captures: air N %.2f, hall Al %.2f, all %.2f'%tuple(t[m&(t.lo<.01)].c.sum()/t[m].c.sum() for m in((t.Z==7)&(t.reg==7),(t.Z==13)&(t.reg==7),t.c>0)))
    A=roomth(src.SET[tg][1],PER[tg]); o=src.points(tg)[0]; m=src.points2(tg); P2=m.W.to_numpy(); base=o.W.where(o.W>0,1.).to_numpy()
    src.tally,s_=_t,src.tally; full=src.points2(tg).W.to_numpy(); src.tally=s_; rat=P2/np.where(full>0,full,1)
    for s in 'GM':
        d,ne=load(tg,s) if False else (None,None)
        ana.RW[tg]=full/base; d,ne=load(tg,s); d['w']=d.w*rat[d.pt]; h=d[d.hard]; g=h.groupby('p2').w.sum(); print(tg,s,'thermal: direct %.1f +- %.1f'%(h.w.sum(),(g**2).sum()**.5),' ROOM1231 raw %.1f +- %.1f'%(A.w.sum(),(A.groupby('id').w.sum()**2).sum()**.5))
        if s=='G': T=pd.concat(dict(room=tab(A,['reg','Z']),G=tab(h,['reg','Z'])),axis=1); print(T.sort_values(('room','v'),ascending=False).head(12).round(1).to_string())
