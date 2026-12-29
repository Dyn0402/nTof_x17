"""t4: region/element split of G4 (npn,nph,b4n) hard and soft per beam neutron: 'moderated' part (flat per beam neutron, 1-3.6 ms) and 'direct' (rising). Captures per pulse by region and element."""
from lib import *; import json
np.set_printoptions(linewidth=220,precision=2,suppress=True)
T=np.array([1.0079,2.2,3.6,5.5,8,11,15,19.95]); En=5.2276e-3*(19.45/T)**2; phi=np.array([ana.npulse(En[i+1],En[i]) for i in range(len(T)-1)])/1e5; REG=['target','chamber','wall','plastic','liquid','frame','floor','hall']
for s in('npn','nph','b4n'):
    x=dict(np.load(H3+f'ref3/room2/full_{s}.npz',allow_pickle=True)); print('==',s,'phi',phi); t=x['t']/1e6; h=(x['kind']==1)&(x['Z']==1)
    for r in range(8):
        for lab,m,lo,hi in(('soft H',h,1,1.75),('hard nonH',~h,3,7)):
            q=m&(x['reg']==r)&(x['e']>lo)&(x['e']<hi); print(REG[r].ljust(8),lab.ljust(9),'%6.0f'%x['w'][q].sum(),'per phi',np.histogram(t[q],T,weights=x['w'][q])[0]/phi)
    C=json.load(open(H3+f'ref3/room2/cap_{s}.json')); a=defaultdict(float); v=defaultdict(float)
    for k,n in C.items(): r,z,nm,mat=k.split('|'); a[r,int(z)]+=n; v[r,mat]+=n
    for r in REG: print('  captures',r,{z:round(n) for (q,z),n in sorted(a.items(),key=lambda u:-u[1]) if q==r and n>300})
