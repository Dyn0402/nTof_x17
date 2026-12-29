import uproot,numpy as np,re,glob
R='/home/dylan/.claude/jobs/22d6414e/tmp/ref5c/'
def ion(k):
    n=q=0
    for f in glob.glob(R+f'ion_{k}_??.log'):
        m=re.search(r'kept (\d+) of (\d+)',open(f).read()); q+=int(m[1]); n+=int(m[2])
    return q/n,q**.5/n
def obs(e): return np.abs(e['em_ke'])
for t,k in (('plW','plastic'),('plN','plastic'),('waW','wall')):
    s=s2=n=0; W=[]
    for i in '123':
        L=open(f'x_{t}{i}.log').read(); n+=int(re.search(r'kept (\d+) of (\d+)',L)[2]); w=uproot.open(f'x_{t}{i}_t0.root')['EventTree']['weight'].array(library='np'); W.append(w)
    w=np.concatenate(W); r,e=w.sum()/n,(w**2).sum()**.5/n; a,b=ion(k); print(t,n,len(w),f'crossing {r:.5f} +- {e:.5f}  ions {a:.5f} +- {b:.5f}  ratio {r/a:.3f} +- {r/a*((e/r)**2+(b/a)**2)**.5:.3f}  max w {w.max():.2f}')
