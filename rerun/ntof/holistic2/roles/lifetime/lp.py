"""lp.py -- sample L with the tail exponent marginalised: Lp(t0, ...) -> tau, err, chi2, ndf, n (average of power law and power law x Maxwell unless shape is given)"""
import fit; from main12b import *
NG=np.arange(2.5,6.01,.25)
def one(t0,maxw,w=.5,g=None,s=None,runs=None,**k):
    g=get(L,t0=t0,runs=runs,**k) if g is None else g; s=slow(L,g) if s is None else s; fit.MAXW=maxw; o=[fitL(g,slow=s[0],eslow=s[1],n=float(n)) for n in NG]; fit.MAXW=False
    c=np.array([x['chi2'] for x in o]); W=np.exp(-(c-c.min())/2-((NG-4)/w)**2/2); W/=W.sum(); t=np.array([x['tau'] for x in o]); e=np.array([x['err'] for x in o]); m=(W*t).sum(); return dict(tau=m,err=((W*(e**2+(t-m)**2)).sum())**.5,chi2=(W*c).sum(),ndf=o[0]['ndf'],n=(W*NG).sum())
def Lp(t0,**k):
    a,b=one(t0,False,**k),one(t0,True,**k); return dict(tau=(a['tau']+b['tau'])/2,err=(a['err']+b['err'])/2,chi2=(a['chi2']+b['chi2'])/2,ndf=a['ndf'],n=(a['n']+b['n'])/2,half=abs(a['tau']-b['tau'])/2,a=a,b=b)
if __name__=='__main__':
    rows=[]
    for nm,rr in(('even',ev),('odd',od),('all',ALL)):
        S=[(t,Lp(float(t),runs=rr)) for t in(18,20,22,25,28,32)]; pick=None
        for i,(t,o) in enumerate(S):
            ok=all(abs(o2['tau']-o['tau'])<max(o2['err']**2-o['err']**2,1e-9)**.5 for _,o2 in S[i+1:]); rows.append(dict(runs=nm,t0=t,tau=bl(o['tau']),err=o['err'],half=o['half'],n=o['n'],chi2=o['chi2'],ndf=o['ndf'],passes=ok)); pick=pick or (t if ok else None)
        print(nm,'rule gives',pick)
    R=pd.DataFrame(rows); R.to_csv('t0.csv',index=False); print(R.round(3).to_string())
