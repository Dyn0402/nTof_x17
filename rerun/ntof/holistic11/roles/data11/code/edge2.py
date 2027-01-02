"""edge2.py RUN -- hydrogen edge in the SAME bunches: PSA list and my finder (fit, height), per bar, no weights"""
import sys; from common import *; import gain2
r=int(sys.argv[1]); z=np.load(f'r_{r}.npz'); MV=z['MV']; K0=3; e=np.load(f'e_{r}.npz'); print(e['H'].shape,z['H_S'].shape,len(e['MV']),np.allclose(e['MV'],MV))
He=e['H']
for c in(0,1):
    for a,b_ in((2,5),(5,8),(8,11),(11,14),(14,17),(17,19)):
        o=[]
        for i,b in enumerate(BAR):
            row=[]
            x=gain2.scan(He[c,i,64+8*a:64+8*b_].sum(0),He[c,i,64+8*19:64+8*23].sum(0),MV,b,r); row+=[x[0]]
            for am in(1,0): x=gain2.scan(z['H_S'][am,c,i,K0+a:K0+b_].sum(0),z['H_S'][am,c,i,K0+19:K0+23].sum(0),MV,b,r); row+=[x[0],x[1]]
            o.append(row)
        o=np.array(o); print(c,'%5.0f-%5.0f'%(TB[a],TB[b_]),'PSA all bunches',o[:,0].round(2),'%.3f'%o[:,0].mean(),'| fit',o[:,1].round(2),'%.3f'%np.nanmean(o[:,1]),'err',np.nanmean(o[:,2]).round(3),'| height',o[:,3].round(2),'%.3f'%np.nanmean(o[:,3]))
