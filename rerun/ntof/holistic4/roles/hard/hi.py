"""hi.py -- the top end of the early spectrum, bars A1 A2 B2: edge position in data against G4 and against single photon lines; late 12B end in the same bars as a check of linearity. Fine bins."""
import lib; lib.P['a']=.20; lib.P['b']=.02
import cand as K; from cand import *
E2=np.arange(2.8,9.01,.2)
def rb(h,s_a=.2,s_b=.02):
    d=cnt(h,sm=False); s=np.sqrt(s_a**2*D+(s_b*D)**2); S2=np.exp(-.5*((D[None]-D[:,None])/s[:,None])**2)/s[:,None]/(2*np.pi)**.5*.1; c=np.r_[0,np.cumsum(d@S2)]; return np.diff(np.interp(E2,np.arange(131)*.1,c))
def mono2(e): h=np.zeros(len(mid)); h[int(round(e*100))]=1; return rb(h)
print('E',E2[:-1].round(1))
for per in('3He','B4C','none'):
    x=loadmc(per); bb=bars(x)
    for b in('A1','A2','B2'):
        i=BARS.index(b); d,v=[u[0,0] for u in cube(per,T,E2,bars_=[b])]; q=bb[bb[:,4]==i]; k=q[:,3].astype(int); t=(q[:,1]>T[0])&(q[:,1]<T[1]); al=(x['kind'][k]==1)&(x['Z'][k]==13); g=np.histogram(q[t,0],E2,weights=q[t,2])[0]; a=np.histogram(q[t&al,0],E2,weights=q[t&al,2])[0]
        print(per,b,'data',d.round(1)); print('      err',np.sqrt(v).round(1)); print('      G4  ',g.round(1)); print('      Al  ',a.round(1))
        # mono fit with G4 Al free and rest fixed*f
        if per!='none':
            gr=[3.2,3.8,4.4,5.,5.5,6.,6.5,7.,7.7]; A=np.array([mono2(e) for e in gr]); vv=v+(.03*d)**2+.1; r,c=nnls((A/np.sqrt(vv)).T,(d-(g-a))/np.sqrt(vv)); print('      photons alone (G4 not-Al fixed) chi2 %.0f/%d'%(c*c,len(d)-9),dict(zip(gr,(r*A[:, :].sum(1)).round(1))))
