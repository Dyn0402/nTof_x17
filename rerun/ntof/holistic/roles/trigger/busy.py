"""busy.py FILE.. -- DREAM busy model fed with the RECORDED triggers, fitted to the accept/reject of strong emulated candidates (>= 1.3 x both edges). Model in busy.c."""
import sys,json,itertools,os,ctypes,numpy as np,pandas as pd
H0='/media/ucla/work/ntof_pass2/holistic/'; PT=np.array([112.,136.,151.,130.]); WT=np.array([26.,35.,38.,37.])
here=H0+'trigger/'; so=f'/tmp/busy_trig_{int(os.path.getmtime(here+"busy.c"))}.so'
if not os.path.exists(so): os.system(f'gcc -O2 -shared -fPIC -o {so} {here}busy.c -lm')
_l=ctypes.CDLL(so); _p=np.ctypeslib.ndpointer; _d=ctypes.c_double
_l.busy.argtypes=[ctypes.c_long,_p('f8'),ctypes.c_long,_p('f8'),_d,_d,ctypes.c_int,_d,_d,_d,ctypes.c_int,ctypes.c_int,_p('i4')]
BEST=dict(s0=8.,s1=197.,M=4,P=1170.,tm=3.0,gate=0.,nbuf=1)
def busy(K,D,free=0,**kw):
    p={**BEST,**kw}; c=np.zeros(len(K),'i4'); _l.busy(len(K),K,len(D),D,p['s0'],p['s1'],p['M'],p['P'],p['tm'],p['gate'],p['nbuf'],free,c); return c>0
def times(n):
    sub='_'.join(n.split('_')[:4]); off=json.load(open(H0+f'match/slimev/{sub}__calibration.json'))['arm_offset_ns']; return np.array([off[a] for a in 'ABCD'])
def load(n,strong=1.3):
    C=pd.read_parquet(f'{here}cand/{n}.parquet'); E=pd.read_parquet(H0+f'match/slimev/{n}_events.parquet'); B=pd.read_parquet(f'{here}pulses/{n}.bunches.parquet'); E=E[E.bunch.isin(B.bunch)]
    a=C.arm.to_numpy(); p=np.maximum(C.p1,C.p2); off=times(n)
    C=C[(C.w>=strong*WT[a])&(p>=strong*PT[a])]; k=np.sort(C.bunch.to_numpy()*1e9+C.t.to_numpy()-off[C.arm.to_numpy()]); k=k[np.r_[True,np.diff(k)>100]]
    D=np.sort(E.bunch.to_numpy()*1e9+np.maximum(E.t_pred_ns.to_numpy(),0)); j=np.clip(np.searchsorted(D,k),1,len(D)-1); d=np.minimum(np.abs(D[j]-k),np.abs(D[j-1]-k)); return k,D,d<60
if __name__=='__main__':
    X=[load(n) for n in sys.argv[1:]]; print([(len(k),round(a.mean(),3)) for k,D,a in X]); R=[]
    G=lambda k:(k%1e9)>1.005e6
    nbuf=2 if ('run_79' in sys.argv[1] or 'run_81' in sys.argv[1]) else 1
    for s0,s1,M,P in itertools.product((6,8.5,11),(194,197,200,203),(2,3,4,5,6),(860,890,1000,1100,1130,1150,1165,1172,1180,1200,1300,1450)):
        s=n=0
        for k,D,a in X: b=busy(k,D,s0=s0,s1=s1,M=M,P=P,nbuf=nbuf); g=G(k); s+=(b==a)[g].sum(); n+=g.sum()
        R.append((round(s/n,5),s0,s1,M,P))
    R=sorted(R); print(R[:6]); s0,s1,M,P=R[0][1:]
    for k,D,a in X:
        b=busy(k,D,s0=s0,s1=s1,M=M,P=P,nbuf=nbuf); t=(k%1e9)/1e6
        for x,y in ((1.005,1.5),(1.5,3),(3,6),(6,12),(12,25),(25,74)):
            m=(t>=x)&(t<y); print(x,y,int(m.sum()),'live share model %.3f'%(1-b[m].mean()),'recorded %.3f'%a[m].mean(),'recorded|live %.3f'%a[m&~b].mean(),'recorded|busy %.4f'%a[m&b].mean())
