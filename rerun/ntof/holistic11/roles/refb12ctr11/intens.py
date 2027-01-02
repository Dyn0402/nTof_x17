"""intens.py -- (a) 11-13.4 MeV no-wall ratio against a wider range of energy scale; (b) the same count per proton in dedicated and parasitic bunches (live time, proton counting)."""
import contextlib,io,json,numpy as np
with contextlib.redirect_stdout(io.StringIO()): exec(open('high.py').read().split('O=[]')[0])
six=[0,1,3,4,5,6]
for lo in(11,11.5):
    p,ep,_,_=rate('prod',42,79,lo,13.4,1.,six); 
    for k in('none','B4C','pre'): print(lo,k,[(g,round(rate(k,4,19.9,lo,13.4,g,six)[0]/ex(4,19.9)/(p/ex(42,79)),2)) for g in(.92,.94,.95,.96,.97,.98,1.,1.02)])
exec(open('/media/ucla/work/ntof_pass2/holistic3/flight/xio.py').read().split('"""',2)[2])
tot={}
for k,rs in(('none',S['none'][:3]),('prod',S['prod'])):
    A={0:[0,0,0],1:[0,0,0]}
    for r in rs:
        nb=json.load(open(P+f'q_{r}.json'))['nb']; d=pd.read_parquet(P+f'q_{r}.parquet',columns=['t','E','bar','gE','b','f']); left=nb
        for i,u in enumerate(url(r)):
            if left<=0 or i>d.f.max(): break
            ix=uproot.open(XF('root://eospublic.cern.ch/'+u))['index'].arrays(['BunchNumber','PulseIntensity'],library='np'); b,p=ix['BunchNumber'],ix['PulseIntensity']; x=d[d.f==i]; u_=b[(p>1e11)&(b<=x.b.max())]; I=dict(zip(b,p)); left-=len(u_)
            w0,w1=(4,19.9) if k=='none' else (42,79)
            for h in(0,1):
                sel=[q for q in u_ if (I[q]>5e12)==bool(h)]; m=x.b.isin(sel)&(x.t>w0)&(x.t<w1)&x.bar.isin(six)&(x.gE<=.15); lo,hi=(10,13.4) if k=='none' else (3,9); A[h][0]+=(m&(x.E>lo)&(x.E<hi)).sum(); A[h][1]+=sum(I[q] for q in sel)/7e12; A[h][2]+=len(sel)
    lo,hi=(10,13.4) if k=='none' else (3,9); c=(C.bar.isin(six)&(C.gE<=.15)&(C.E>lo)&(C.E<hi)).sum()/Lc*(w1-w0)*1e-3
    v=[((a[0]-c*a[2])/a[1],a[0]**.5/a[1],a[2],a[1]/a[2]) for a in(A[1],A[0])]; print(k,lo,hi,'dedicated %.4f+-%.4f (%d bunches, %.2f)'%v[0],'parasitic %.4f+-%.4f (%d, %.2f)'%v[1],'ratio %.3f'%(v[0][0]/v[1][0]))
