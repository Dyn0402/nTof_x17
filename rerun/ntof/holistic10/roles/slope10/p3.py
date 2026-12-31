from p2 import *
def est(q,nm,quiet=False):
    sg=q.arm2.map(lambda a:O_[a][0]).to_numpy(float); of=q.arm2.map(lambda a:O_[a][1]).to_numpy(float); um=sg*(q.ul2+L*q.tl2)-of; uc=sg*(q.ul2+L*q.cl2)-of; c=-175+100*q.g2.to_numpy(float); d=(uc-um).to_numpy(); r=(c-um).to_numpy(); k=np.abs(um)<200; d,r=d[k],r[k]
    f=lambda i:(r[i]*d[i]).sum()/(d[i]**2).sum(); i=np.arange(len(d)); rg=np.random.default_rng(1); e=np.std([f(rg.integers(0,len(d),len(d))) for _ in range(400)]); 
    if not quiet: print('  %-26s n %d  wall point moves from the measured to the capsule line by a share %.2f +- %.2f'%(nm,k.sum(),f(i),e)); 
    return f(i),e
if __name__=='__main__':
    q=s[s.g2.notna()]
    for nm,k in (('off',q.off),('side>.2',q.ru2.abs()>.2),('side>.3',q.ru2.abs()>.3),('side .1-.2',q.ru2.abs().between(.1,.2)),('side<.1',q.ru2.abs()<.1),('side .2-.4',q.ru2.abs().between(.2,.4)),('A off',q.off&(q.arm2=='A')),('C off',q.off&(q.arm2=='C')),('D off',q.off&(q.arm2=='D'))): est(q[k],nm)
