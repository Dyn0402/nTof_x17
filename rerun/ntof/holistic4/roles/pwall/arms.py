"""arms.py -- the same share fit (final.py) for each arm alone and with one arm left out: how stable is the inner share? -> arms.csv"""
src=open('final.py').read().split("if __name__=='__main__':")[0]; exec(src); R=[]
for f in(1.,.976):
    for nm,b in [(a,[i]) for i,a in enumerate('ABCD')]+[('without '+a,[j for j in range(4) if j!=i]) for i,a in enumerate('ABCD')]:
        # caps of arms not used are not constrained by res: hold the total by using the full fit's caps for them
        full=fit(f=f)[0].x; I,Ih=mix(CG,1),mix(CG,0)
        def res(p):
            cap=full[:4].copy(); cap[b]=p[:len(b)]; hc=(cap*Q['caps'][0]).sum(); hi=p[-1]*Ih.sum(); tot=(hc+hi)/(1-.0643); M=cap[:,None,None]*Q['caps'][1]+p[-1]*I+.0072*tot/Q['wall'][0].sum()*Q['wall'][1]+.0571*tot/Q['chamber'][0].sum()*Q['chamber'][1]; M=np.stack([M[:,0]*f,M[:,1]+(1-f)*M[:,0]],1); return ((Y-M)/np.hypot(e,.05*M))[b][:,:,:5].ravel()
        r=least_squares(res,np.r_[full[b],full[4]],x_scale=100.); J=np.linalg.inv(r.jac.T@r.jac); cap=full[:4].copy(); cap[b]=r.x[:-1]; hi=r.x[-1]*Ih.sum(); tot=((cap*Q['caps'][0]).sum()+hi)/(1-.0643); R.append(dict(f=f,arms=nm,inner=hi/tot,e=J[-1,-1]**.5*Ih.sum()/tot,chi2=2*r.cost,ndf=len(r.fun)-len(r.x)))
R=pd.DataFrame(R); R.to_csv('arms.csv',index=False); print(R.round(3).to_string())
