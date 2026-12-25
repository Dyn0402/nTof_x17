"""stack.py -- summed histograms (0.1 ms, 1-80 ms) of emulated triggers for groups of runs, per arm and pulse class -> stack.npz"""
from lib import *
def group(r):
    if r<224355: return 'none'
    if r<224450: return 'Marex'
    if r<=224454: return 'B4C'
    if r<224489: return '3He_lowgain'
    if r<224530: return '3He_17-22Jul'
    if r<224580: return 'prod_pre27'
    if r<224664: return 'prod_lead'
    return 'prod_nolead'
B=np.arange(1,80.01,.1); H={}
for f in sorted(glob.glob(D+'coinc/pairs_*.npz')):
    r=int(f[-10:-4]); P,dt,bl,q=prep(r)
    if len(bl)<40: continue
    T=trig(P,dt=dt); S=trig(P,dt=dt,shift=150.); par=dict(zip(bl,q<.86)); g=group(r)
    for c in(0,1):
        tk=np.array([par[b] for b in T['b']])==c if len(T) else np.zeros(0,bool); sk=np.array([par[b] for b in S['b']])==c if len(S) else np.zeros(0,bool); m=(q<.86)==c
        h=np.stack([np.histogram(T['t'][tk&(T['a']==a)],B)[0] for a in range(4)]); s=np.stack([np.histogram(S['t'][sk&(S['a']==a)],B)[0] if len(S) else h[0]*0 for a in range(4)])
        x=H.setdefault((g,c),[np.zeros_like(h),np.zeros_like(h),0.,0,[]]); x[0]+=h; x[1]+=s; x[2]+=q[m].sum(); x[3]+=m.sum(); x[4].append(r)
np.savez(D+'stack.npz',B=B,**{f'{g}|{c}|{n}':np.array(v) for (g,c),x in H.items() for n,v in zip(('h','s','Q','nb','runs'),x)})
for (g,c),x in H.items(): print(g,['ded','par'][c],'Q',round(x[2]),'bunches',x[3],'trig',x[0].sum(1),x[4])
