"""m1.py -- how large can a second source be next to the capsule (1.2 mm fibre)? height only, and all bins"""
from c1 import *
S=np.r_[DW[:,0],DB[:,0],DY[:,0]]; eS=np.r_[DW[:,1],DB[:,1],DY[:,1]]; T=lambda f,d='../short9/sim/':tm(f,d=d)[0]
m,F,N,co=T('bp_w12','sim/'),T('f_w12','sim/'),T('n_w12','sim/'),T('bp_coil'); inc=1412*m+61*co+369*F+245*N
for nm,base in(('26mAl only',m),('INCL mix',inc)):
    for k in('g613','g178','bp_plate','al_far'):
        for l,s in(('height',iy),('all',slice(0,29))):
            q=T(k); M=np.array([base[s],q[s]]).T/eS[s,None]; Y=S[s]/eS[s]; C=np.linalg.inv(M.T@M); x=C@(M.T@Y); er=np.sqrt(C[1,1]); w3=q[1:10].sum(); c=((Y-M@x)**2).sum(); a=(M[:,0]@Y)/(M[:,0]@M[:,0]); print(f'{nm:10s} + {k:8s} {l:6s}: second source {x[1]*w3:5.0f} +- {er*w3:3.0f} wall pulses, chi2 {((Y-a*M[:,0])**2).sum():.1f} -> {c:.1f}, 95 % limit {(max(x[1],0)+1.64*er)*w3:.0f}')
