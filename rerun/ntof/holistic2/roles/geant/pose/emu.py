"""emu.py <name> <first file> <last file> <seed> [extra 0|1] -- smooth model of the band crossings (4 arms x 11 heights) as a function of (x_c, z_c, ax, az, dx, dz, width): 420 random design points, polynomial of second order plus cubic terms in dx, dz, width. Needed because the crossing of a weighted sample is noisy at 0.1 mm, more than the small numerical steps of the fit move it. -> cache/emu_<name>.npz"""
import sys; from clos import *
LO=np.array([-20,-14,-.09,.02,2.,-4.,.75]); HI=np.array([-10.,-3,.05,.20,17.,14.,1.5]); MI,HW=(LO+HI)/2,(HI-LO)/2
def basis(p):
    u=(np.atleast_2d(p)-MI)/HW; c=[np.ones(len(u))]+[u[:,i] for i in range(7)]+[u[:,i]*u[:,j] for i in range(7) for j in range(i,7)]; t=(4,5,6); c+=[u[:,i]*u[:,j]*u[:,k] for i in t for j in t if j>=i for k in t if k>=j]; return np.stack(c,1)
if __name__=='__main__':
    nm,f0,f1,sd=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]); ex=X if len(sys.argv)<6 or sys.argv[5]=='1' else 0.; M=Model('ACDB','p10',1,files=range(f0,f1),extra=ex,seed=sd); r=np.random.default_rng(sd); n=420; P=LO+(HI-LO)*r.random((n,7)); Y=np.zeros((n,4,11)); E=np.zeros((n,4,11)); t=time.time()
    for i,p in enumerate(P):
        M.wid=p[6]; q=(p[0],p[1],p[2],p[3],p[0]+p[4],p[1]+p[5])
        for j,a in enumerate('ACDB'): c=M.curve(a,q); Y[i,j],E[i,j]=c[:,0],c[:,1]
    A=basis(P); K=np.zeros((4,11,A.shape[1])); S=np.zeros((4,11))
    for j in range(4):
        for h in range(11): k=np.isfinite(Y[:,j,h]); c=np.linalg.lstsq(A[k],Y[k,j,h],rcond=None)[0]; z=Y[k,j,h]-A[k]@c; k2=abs(z)<4*np.std(z); c=np.linalg.lstsq(A[k][k2],Y[k,j,h][k2],rcond=None)[0]; K[j,h]=c; S[j,h]=np.std((Y[k,j,h]-A[k]@c)[k2])
    np.savez(f'cache/emu_{nm}.npz',K=K,S=S,E=np.nanmedian(E,0)); print(nm,'minutes %.1f'%((time.time()-t)/60)); print('rms of the design points about the smooth model, mm\n',S.round(2),'\nstatistical error of the model curve\n',np.nanmedian(E,0).round(2))
