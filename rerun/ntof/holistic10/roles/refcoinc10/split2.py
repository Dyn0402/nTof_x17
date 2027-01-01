"""split2.py -- late tracks: falling (29.14 ms) and constant part by |px| ; partner share of the falling part"""
import sys; sys.argv=['x']; exec(open('split.py').read().split("O=[]")[0].replace("R['d']=","R['d']=",1)) if 0 else None
import io,contextlib
src=open('split.py').read().split("tn=pd.read_csv")[0]
with contextlib.redirect_stdout(io.StringIO()): exec(src)
E=np.linspace(34,74,9); X=29.14*(np.exp(-E[:-1]/29.14)-np.exp(-E[1:]/29.14)); A=np.c_[X,np.diff(E)]
def fit(v): w=1/np.maximum(v,1); Ci=np.linalg.inv((A.T*w)@A); p=Ci@(A.T*w)@v; return p[0]*X.sum(),np.sqrt(Ci[0,0])*X.sum(),p[1]*40
for a in'AC':
    for lo,hi in((0,20),(20,40),(40,80),(80,160),(160,400)):
        n=np.histogram(u.ms[(u.win==1)&(u.arm==a)&(u.a>=lo)&(u.a<hi)],E)[0]; N,eN,c=fit(n); m=(R.win==1)&(R.arm==a)&(R.ap>=lo)&(R.ap<hi)&on; o=[]
        for nm,s in(('Pnb',(R.kind==0)&(R.rel==0)),('Pop',(R.kind==0)&(R.rel==1)),('Wnb',(R.kind==1)&(R.rel==0)),('Wop',(R.kind==1)&(R.rel==1))): v=np.histogram(R.ms[m&s],E)[0]; q=fit(v); o.append('%s %.2f+-%.2f (const %.0f%%)'%(nm,100*q[0]/N,100*q[1]/N,100*q[2]/max(v.sum(),1)))
        print(a,lo,hi,'tags',n.sum(),'const %.2f'%(c/n.sum()),' | '.join(o))
