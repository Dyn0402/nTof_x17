from bench_ana import *
for a in 'AC':
    S={s:getb(a,s) for s in ('real','digi','shared')}; Q={s:(eff(r),boot(r,M=200)) for s,r in S.items()}
    for s in Q: print(a,s,Q[s][0].round(3),Q[s][1].std(0).round(3))
    for u,v in (('real','digi'),('shared','digi')): x=Q[u][0][2:].mean()/Q[v][0][2:].mean(); z=Q[u][1][:,2:].mean(1)/Q[v][1][:,2:].mean(1); print('   ',u,v,'>24 mm flat mean %.3f +- %.3f'%(x,z.std()))
