"""halves.py -- delay and flight-path test of delay.py on two halves of the counters (arms A+C, B+D) -> halves.csv"""
import contextlib,io
with contextlib.redirect_stdout(io.StringIO()): exec(open('delay.py').read().split("R=pd.DataFrame(R); R['sum']")[0])
O=[]
for L in(1,0):
    for n_,B in(('A+C',[0,1,4,5]),('B+D',[2,3,6,7])):
        def ch(p,s):
            f=lambda x:z[f'{L}_{p}_{x}'][B].sum(0); m=f('m'); V=np.diag(f('v')+(.1*f('g'))**2+(.2*f('e'))**2)+np.outer(f('dg'),f('dg')); I=np.linalg.inv(V); s=s/s.sum(); a=s@I@m/(s@I@s); return (m-a*s)@I@(m-a*s)
        for lab,s in [(f'tau {x} ms',shape(0,x)) for x in(0,.1,.2,.3,.5,1,2)]+[(f'flight {x} m',shape(0,0,x)) for x in(1,2,3,5)]+[('1/v',shape(1))]: O.append(dict(lead=L,half=n_,src=lab,**{p:ch(p,s) for p in P}))
O=pd.DataFrame(O); O['sum']=O[list(P)].sum(axis=1); O.to_csv('halves.csv',index=False); print(O.pivot(index='src',columns=['lead','half'],values='sum').round(0))
q=pd.read_csv('parts_all.csv'); x=np.load('/media/ucla/work/ntof_pass2/holistic4/hard/mc_3He.npz',allow_pickle=True); m=(x['kind']==1)&np.isin(x['Z'],[26])&(x['ms']>1.0079)&(x['ms']<19.95); d=np.linalg.norm(np.c_[x['x'],x['y'],x['z']]-[-12,-35,-6],axis=1); h=((x['p']>3)&(x['p']<7)).sum(1)*x['w']; print('3He, Fe beyond 1.3 m, hard by beam energy decade',{float(l):round(float(h[m&(d>1300)&(x['lo']==l)].sum()),1) for l in np.unique(x['lo'])})
