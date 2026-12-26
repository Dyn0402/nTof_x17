"""cuts_test.py -- C1.2: threshold of the candidates per sub-run in m, position and width of the peak against each cut"""
from refcommon import *; import sys; sys.path.insert(0,'fit'); Y=398.58/512
d=pool(); rng=np.random.default_rng(1)
t=d.groupby('row').mb.quantile([.01,.05]).unstack(); print('candidate m quantiles 1,5 %:\n',t.round(3).T.to_string())
def good(p,sx=.5,lx=40,sy=.6,ly=60,du=60,a=.2,r=12): return (p.st2f_x<sx)&(p.slf_x<lx)&(p.st2f_y<sy)&(p.slf_y<ly)&(p.nstr<90)&p.u.between(-40,900)&((p.u_x-p.u_y).abs()<du)&(p.asym.abs()<a)&p.p_x.between(8*Y,503*Y)&p.p_y.between(32*Y,474*Y)&(p.r_mu>r)&~p.dead_x&~p.dead_y
def ml(e,lo=.28,hi=.72):
    e=e[(e>lo)&(e<hi)]; f=lambda v:1e9 if not(.35<v[0]<.65 and .015<v[1]<.15 and 0<=v[2]<=1) else -np.log(v[2]*np.exp(-.5*((e-v[0])/v[1])**2)/v[1]/2.5066+(1-v[2])/(hi-lo)).sum()
    return min((minimize(f,[m,.05,.7],method='Nelder-Mead') for m in(.42,.46,.52)),key=lambda r:r.fun).x
def rep(l,e):
    e=np.asarray(e); w=e[(e>.28)&(e<.72)]
    if len(w)<15: return
    r=ml(e); B=np.array([ml(rng.choice(e,len(e))) for _ in range(50)]).std(0); h=np.histogram(e,[.15,.25,.35,.55,.65,.8])[0]; print(f'{l:34s} n {len(w):4d} mean {r[0]:.3f}+-{B[0]:.3f} sig {r[1]:.3f}+-{B[1]:.3f} share {r[2]:.2f}; n in .15-.25-.35-.55-.65-.8 {h.tolist()}  dens(.35-.55)/sidebands {h[2]/2/((h[1]+h[3])/2+1e-9):.2f}')
for g,c in(('490 V',d.S.isin(['A1','A2'])),('low V',d.S.str.startswith('low'))):
    q=d[c]; print('\n==',g)
    for l,k in(('nominal',{}),('asym<0.1',dict(a=.1)),('asym<0.45 (none)',dict(a=9)),('width xy /2',dict(sx=.25,sy=.3)),('width xy x3',dict(sx=1.5,sy=1.8)),('long. /2',dict(lx=20,ly=30)),('long. x2',dict(lx=80,ly=120)),('all shape cuts off',dict(sx=99,sy=99,lx=999,ly=999,du=999,a=9)),('du<25',dict(du=25)),('r>20',dict(r=20)),('r>40',dict(r=40)),('r>80',dict(r=80)),('r>12 & <40',dict(r=12))):
        e=q[good(q,**k)]; e=e[e.r_mu<40] if '<40' in l else e; rep(l,e.mb)
    # fails exactly the shape cuts, passes nothing changed otherwise
    b=q[good(q,sx=99,sy=99,lx=999,ly=999)&~good(q)]; rep('REJECTED by shape cuts',b.mb)
    x=q[good(q)]; rep('x view only',x.bx); rep('y view only',x.by)
    n=q[q.r_mu.isna()].assign(r_mu=1e3); rep('no muon, nominal',n[good(n)].mb)
