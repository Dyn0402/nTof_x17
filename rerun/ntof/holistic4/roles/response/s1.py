from scanlib import *; import sys; r=int(sys.argv[1]); O,TE,AE=load(r); np.set_printoptions(linewidth=200,precision=3,suppress=True); print({k:round(v['Q']['A']) for k,v in O.items()},TE)
T=slice(2,5)   # 2-11 ms
NN=np.array([3000,1500,700,300,120,50,20.])
for b in BARS:
    print(b); 
    for k in sorted(O,key=lambda k:(O[k]['V'] or 0)):
        v=O[k]; h=v['H'][b][T].sum(0)/v['Q'][b[0]]; print('  ',k,v['V'],mv_at(h,AE,NN).round(1))
