"""steps2.py -- which correction takes the chi2 of A down; halves of the runs; unrelated tracks by distance from the data (|dt|>240 ns)"""
from sep2 import *
g=pd.read_csv(W2+'holistic9/page5/separation.csv')
for a in 'AC':
    p=g[g.arm==a]; y,Vd,m,V,q=run(a,.85,'w1'); y0,_,m0,V0,_=run(a,.85,'w0'); ci=lambda r,V_:r@np.linalg.inv(V_)@r; dg=lambda r,e:(r**2/e**2).sum(); pe=np.hypot(p.data_err,p.exp_err).to_numpy(); pm=p.exp.to_numpy(); py=p.data.to_numpy(); X=q['xray']; b=p.rest.to_numpy(); oldX={'A':7.74,'C':3.96}[a]
    print(a,'page %.1f'%dg(py-pm,pe),'| page errors, X corrected %.1f'%dg(py-pm+b/b.sum()*oldX-X,pe),'| page mean, new covariance %.1f'%ci(py-pm,Vd+V0),'| both %.1f'%ci(y0-m0,Vd+V0),'| + turned beam %.1f'%ci(y-m,Vd+V),'| new, diagonal errors %.1f'%dg(y-m,np.sqrt(np.diag(Vd+V))))
    d=D[(D.arm==a)&(abs(D['dt'])>240)]; L=(d.fm<.70); u=q['unrel']; h=1e5*np.histogram(d['sep'],BF)[0]/O.N[a,'all']; h7=1e5*np.histogram(d['sep'][L],BF)[0]/O.N[a,'all']; late=O.late_silent[a,'all']*KE[a]; print('   |dt|>240: seen',h.round(1),h.sum().round(1),' f<.7',h7.round(1),'\n   predicted, unrelated',(u/u.sum()*late).round(1),late.round(1))
    for hh in (0,1): y,Vd,m,V,_=run(a,.85,'w1',half=hh); print('   half',hh,'ratio',(y/m).round(2),'chi2 %.1f'%ci(y-m,Vd+V))
    # common factor of all errors: near/far
    y,Vd,m,V,_=run(a,.85,'w1'); n=np.r_[np.ones(4),np.zeros(3)]; f=1-n; r=(y@n)/(m@n)/((y@f)/(m@f)); gd=n/(y@n)-f/(y@f); gm=n/(m@n)-f/(m@f); print('   (<80)/(>80) data/sim %.2f +- %.2f'%(r,r*np.sqrt(gd@Vd@gd+gm@V@gm)))
