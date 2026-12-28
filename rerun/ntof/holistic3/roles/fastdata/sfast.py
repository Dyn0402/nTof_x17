"""sfast.py -- silicon monitor, fast counts / slow counts (1.37-4.32 ms = 0.1-1 eV), 2026 against the 2021 flux run, per detector and run. Amplitudes in units of the triton peak (0.02-0.1 ms). -> sfast.csv"""
import glob,numpy as np,pandas as pd
L=18.90; c=.299792458; mn=939.565
def E_of(x): t=x+L/c; b=L/t/c; return mn*(1/np.sqrt(1-b*b)-1)
def x_of(E): g=1+E/mn; b=np.sqrt(1-1/g**2); return L/c/b-L/c
W=[(30,60),(20,30),(13.6,20),(10,13.6),(7,10),(5,7),(3,5),(1.5,3),(.6,1.5),(.1,.6),(.01,.1)]; print([(w,round(x_of(w[1])),round(x_of(w[0]))) for w in W])
G={}; TR={}
for f in sorted(glob.glob('sf/sf_*.npz')):
    r=int(f[-10:-4]); z=np.load(f); 
    if z['q']<100 or z['S'].sum()==0: continue
    P=z['P']; per='2021' if r<220000 else ('2026 none' if r==224345 else '2026 B4C' if r==224451 else '2026')
    for d in(1,2,3,4):
        p=P[P['d']==d]; s=p[(p['x']>5e3)&(p['x']<1e5)]; h,e=np.histogram(s['a'],np.arange(0,120000,250) if False else np.linspace(0,np.percentile(s['a'],99.5)*1.1,240)); m=(e[1:]+e[:-1])/2; lo=m>.4*np.percentile(s['a'],97); hh=np.convolve(h,np.ones(5)/5,'same'); tr=m[lo][np.argmax(hh[lo])]; TR[r,d]=tr
        flash=1.
        for w in W:
            q=(p['x']>x_of(w[1]))&(p['x']<=x_of(w[0])); a=p['a'][q]/tr
            for thr in(.45,.8,1.3,2.): k=(per,d,w,thr); g=G.setdefault(k,[0,0,0.]); g[0]+=(a>thr).sum(); g[1]+=z['S'][d]; g[2]+=float(z['q'])
print({k:round(v) for k,v in TR.items() if k[0] in(211785,211848,224540,224700,224345,224451)})
rows=[dict(per=k[0],d=k[1],lo=k[2][0],hi=k[2][1],thr=k[3],n=v[0],slow=v[1],q=v[2]) for k,v in G.items()]; R=pd.DataFrame(rows); R.to_csv('sfast.csv',index=False)
A=R.groupby(['per','lo','hi','thr'])[['n','slow','q']].sum().reset_index(); A['r']=A.n/A.slow; A['e']=1/np.sqrt(np.maximum(A.n,1)); B=A[A.per=='2021'].set_index(['lo','thr'])
for per in('2026','2026 none','2026 B4C'):
    a=A[A.per==per].set_index(['lo','thr']); q=pd.DataFrame(dict(n21=B.n,n26=a.n,per_pulse26=a.n/a.q*1e3,ratio=a.r/B.r,err=a.r/B.r*np.hypot(a.e,B.e))); print(per); print(q.sort_index(ascending=[False,True]).round(3).to_string() if per=='2026' else q.xs(.8,level=1).sort_index(ascending=False).round(3).to_string())
print('per detector, 13.6-20 and 7-13.6 MeV, thr .8'); 
for lo in(13.6,10,7,3):
    v=R[(R.lo==lo)&(R.thr==.8)].pivot(index='d',columns='per',values='n')/R[(R.lo==lo)&(R.thr==.8)].pivot(index='d',columns='per',values='slow'); n=R[(R.lo==lo)&(R.thr==.8)].pivot(index='d',columns='per',values='n'); print(lo,(v['2026']/v['2021']).round(2).tolist(),'+-',(v['2026']/v['2021']*np.sqrt(1/n['2026']+1/n['2021'])).round(2).tolist())
