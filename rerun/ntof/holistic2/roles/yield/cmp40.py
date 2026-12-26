"""cmp40.py -- the two 12B vertex lists with the same binary, geometry and pose. counts per 1000 decays per arm."""
import numpy as np,sys
B='/media/dylan/data/x17/holistic2/yield/sim/'; rd=lambda t:np.fromfile(B+t+'_light.f32','f4')
for t in sys.argv[1:]:
    a=rd(t); a=a[:len(a)//29*29].reshape(-1,29); n=int(open(B+t+'_n.txt').read())
    for ep in(1,3,4,5): c=np.array([((a[:,1]==k)&(a[:,[3,10]].max(1)>ep)&(a[:,[17,20,23,26]].max(1)>.3)).sum() for k in(2,1,3,0)]); print(t,'plastic >',ep,'A B C D',(c/n*1e3).round(2),'+-',(c.mean()**.5/n*1e3).round(2))
