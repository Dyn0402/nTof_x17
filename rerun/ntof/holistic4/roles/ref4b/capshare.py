"""capshare.py -- claim 6: hard plastic pulses (3-7 MeV, 1-20 ms, 8 bars) of the 3He room run by place of the capture; what the measured capsule excess can add"""
import sys,os; sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic4/hard'); os.chdir('/media/ucla/work/ntof_pass2/holistic4/hard')
from lib import *
r=pd.read_parquet('../captrk/room_clu.parquet',columns=['job','vol','name','tag']).drop_duplicates('vol').set_index('vol')
import ana; x=loadmc('3He'); print(sorted(x)); b=bars(x); q=b[:,3].astype(int); k=(b[:,0]>3)&(b[:,0]<7)&(b[:,1]>1.0079)&(b[:,1]<19.95); X,Y,Zc=x['x'][q],x['y'][q],x['z'][q]; cap=(np.hypot(X+12,Zc+6)<30)&(Y>-80)&(Y<40); al=x['Z'][q]==13
tot=b[k,2].sum()
for lo,hi,f in((1.0079,3,1.),(3,5,1.),(5,8,.7),(8,12,.75),(12,19.95,.2)): pass
def s(m): w=b[k&m,2]; return w.sum(),(4*w**2).sum()**.5
print('hard total',tot,'capsule Al',s(cap&al),'capsule all',s(cap),'H captures',s(x['Z'][q]==1))
for lab,ed in(('ratio 1.6-2.1 as measured',{(1.0,3.):1.1,(3.,5.):1.1,(5.,8.):.70,(8.,10.):.79,(10.,12.):.56,(12.,14.):.23,(14.,20.):0.}),): print(lab,sum(s(cap&al&(b[:,1]>a)&(b[:,1]<c))[0]*e for (a,c),e in ed.items()))
rr=np.hypot(X,Zc); near=(rr<900)&(abs(Y)<900); print('within .9 m, not capsule',s(near&~cap),'beyond',s(~near))
