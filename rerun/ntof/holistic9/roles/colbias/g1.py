"""g1.py -- digitised 12B electrons on the dead strips: reconstructed crossing against the true one, by reconstructed x; and how many are lost"""
from cm import *
import sys
def load(a):
    d=pd.read_parquet(f'dg/b12_{a}.parquet'); al=d; d=d[(d.x_ok==True)&(d.x_quality_ok==True)&(d.y_ok==True)&(d.y_quality_ok==True)].copy(); up=d.x_p0-199.29; g=(d.x_tan_theta.abs()<.5)&((d.x_tan_theta.abs()-d.tan_u.abs()).abs()<.1)
    st=np.sign(np.corrcoef(d.x_tan_theta[g],d.tan_u[g])[0,1]); sp=np.sign(np.corrcoef(up[g],d.u_mesh[g])[0,1]); d['x_local']=sp*up; d['tr']=st*d.x_tan_theta; d=d[(d.tr.abs()<.5)&(d.y_tan_theta.abs()<.5)]; return al,d
if __name__=='__main__':
    a=sys.argv[1]; LD={'C':239.6,'D':239.6}[a]; al,d=load(a); c={'C':27.5,'D':19.1}[a]; d['u']=d.x_local-LD*d.tr-c; d['ut']=d.u_mesh-LD*d.tan_u-c; print('events',len(al),'reconstructed',len(d)); e=[float(v) for v in sys.argv[2].split(',')]; O=[]
    D=el(a); D['du']=D.u-np.median(D.u[(D.u-np.median(D.u)).abs()<60]); D=D[D.du.abs()<60]
    for lo,hi in zip(e[:-1],e[1:]):
        z=d[d.x_local.between(lo,hi)&(d.u.abs()<60)]; T=al[al.u_mesh.between(lo,hi)]; s=(z.x_local-z.u_mesh); n=lambda x:1.25*r68(x)/np.sqrt(max(len(x),1)/(2. if a=='C' else 1.)); q=z.u-z.ut
        r=(lo,hi,len(T),len(z),len(z)/max(len(T),1),np.median(z.u) if len(z) else np.nan,n(z.u),np.median(z.ut) if len(z) else np.nan,np.median(q) if len(z) else np.nan,n(q),np.median(s) if len(z) else np.nan,D.du[D.x_local.between(lo,hi)].median(),D.x_local.between(lo,hi).sum()/(hi-lo)); O.append(r); print('%4d %4d true %4d reco %4d ratio %.2f | median reco %6.1f+-%.1f true %6.1f | reco-true %5.1f+-%.1f | x shift %5.1f | data %6.1f, tracks/mm %d'%r)
    pd.DataFrame(O,columns='lo hi ntrue nreco ratio med emed medtrue diff ediff xshift data dens'.split()).to_csv(f'g1_{a}.csv',index=False)
