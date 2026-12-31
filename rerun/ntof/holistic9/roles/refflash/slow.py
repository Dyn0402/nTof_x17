import sys,glob; sys.path.insert(0,'../flashbeam'); import numpy as np,red9
red9.W='/media/ucla/work/ntof_pass2/holistic9/refflash/out/'
for t in('none_S','b4c_S','he_S'):
    o=[]
    for f in sorted(glob.glob(f'out/{t}.*_t0.root')):
        try: o.append(red9.part(f[4:-8]))
        except Exception as x: print(f,'not ready')
    if o: s=np.mean([x[0] for x in o],0); C=sum(x[1] for x in o)/len(o)**2; print(t,len(o),[round(x[0].mean(),2) for x in o],'mean %.2f +- %.2f'%(s.mean(),np.sqrt(C.sum())/4),'ABCD',s.round(2),'+-',np.sqrt(np.diag(C)).round(2))
