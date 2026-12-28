"""silicon monitor dips, own fit (campaign histogram of role flight): transmission exp(-n sigma_tot) through the length spread"""
from scan import *; import br_en
def tot(n):
    e,s=rd(n); br_en.G=G.replace('Capture','Elastic'); e2,s2=br_en.rd(n); br_en.G=G; return lambda E:np.interp(E,e,s)+np.interp(E,e2,s2)
z=np.load('../flight/d/sili_a.npz'); TE=z['TE']/1e3; Y=z['H'][:,:,1:5,:,14:].sum((0,1,2,4))
for nm,iso,E0,lo,hi,n,ns in (('Mn 337','25_55_Manganese',337,60,95,3,(3e-5,6e-5,1e-4,1.5e-4,2.5e-4)),('Al 5.9k','13_27_Aluminum',5900,14.5,23,4,(.012,.018,.024,.03,.04))):
    v,T=reb(Y,TE,lo,hi,n); B=design(T,3); s=tot(iso); d,p=spread(E0); k=p>1e-3
    for t0 in (0,):
        best=[]
        for a in ns:
            for H in np.arange(18.6,19.2,.01):
                vv=(H+d[k])[:,None]/(T[None]-t0+H/C); E=M*(1/np.sqrt(1-(vv/C)**2)-1); m=(p[k][:,None]*np.exp(-a*s(E))).sum(0)/p[k].sum(); D=B*m[:,None]; w=1/np.sqrt(v); c,*_=np.linalg.lstsq(D*w[:,None],v*w,rcond=None); best.append(((((v-D@c)*w)**2).sum(),H,a))
        q=min(best); ok=[b[1] for b in best if b[0]<q[0]+1]; print(nm,'H %.3f'%q[1],'range',min(ok).round(3),max(ok).round(3),'n',q[2],'chi2',round(q[0]),'/',len(v)-7)
