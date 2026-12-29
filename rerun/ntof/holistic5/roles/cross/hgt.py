"""hgt.py -- height of the entry track at the wall, 20-200 mm: data (late, early) against births as used and even in height. -> hgt.csv"""
import sys,io; sys.argv=['x','20','200']; from contextlib import redirect_stdout
with redirect_stdout(io.StringIO()): exec(open('cmp.py').read())
E=np.array([-250,-150,-100,-50,0,50,100,150,250.])
def ys(z): 
    f=lambda i:(z['p0_y'+i]+(332-z['p0_z'+i].abs())*z['d_y'+i]/z['d_z'+i].abs()).to_numpy(); return f('1'),f('2')
def hd(sl):
    x=D[D.inn&D.w.isin(sl)]; a,b=ys(x); yi=np.where(x.trig_in,a,b); a,b=ys(off); yo=np.maximum(a,b); c=len(off)*sum(LIVE[s] for s in sl)/BOFF/len(off); h=np.histogram(yi,E)[0]; k=np.histogram(yo,E)[0]; return h-c*k,np.sqrt(h+c*c*k)
def sy(i): t=S['ty'+i]*np.sign(S['gz'+i]); return (S['gy'+i]+(332-S['gz'+i].abs())*t).to_numpy()
yi=np.where(S.trig_in,sy('1'),sy('2')); w0=S.w0*spec(S['T'].to_numpy(),F12[2]); R=dict(lo=E[:-1])
for n,w in (('used',w0),('flat',w0*S.fl)): h=np.histogram(yi,E,weights=w)[0]; R[n]=h/h.sum(); R['e_'+n]=np.sqrt(np.histogram(yi,E,weights=w**2)[0])/h.sum()
for n,sl in (('late',(2,)),('early',(0,1))):
    h,e=hd(sl); R[n]=h/h.sum(); R['e_'+n]=e/h.sum()
    for m in ('used','flat'): k=slice(0,None); print(n,m,'chi2 %.1f / 7'%(((R[n]-R[m])**2/(R['e_'+n]**2+R['e_'+m]**2)).sum()))
R=pd.DataFrame(R); R.to_csv('hgt.csv',index=False); print(R.round(3).to_string())
