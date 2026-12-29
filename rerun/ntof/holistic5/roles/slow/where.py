"""where.py -- where prompt and wandered Geant4 pulses (1-3 MeV) are captured, per target and time; capsule region share of wandered -> where.csv"""
import numpy as np,pandas as pd
T=np.array([1.0079,2.4,5,9,14,19.95]); R=[]
for p in('none','B4C','3He'):
    y=np.load(f'/media/ucla/work/ntof_pass2/holistic4/hard/mc_{p}.npz',allow_pickle=True); q0=y['p']; x={k:np.r_[y[k],y[k]] for k in('t','E0','w','kind','Z','x','y','z')}; e=np.r_[q0[:,0],q0[:,1]]
    ms=x['t']/1e6; d=ms-72.2985*19.5/np.sqrt(x['E0'])*1e-3; X,Yy,Zz=x['x'],x['y'],x['z']; r=np.hypot(X+12,Zz+6)
    if p=='none': print('coordinate range',[np.percentile(v,[1,50,99]).round(0) for v in(X,Yy,Zz)],'kinds',np.unique(x['kind'],return_counts=True))
    reg=np.select([(r<40)&(abs(Yy+35)<90),r>2000,(np.hypot(X,Zz)<900)&(abs(Yy)<700),Yy<-1200],['capsule','walls','set-up','floor+pile'],'hall')
    for n,(a,b) in dict(soft=(1,1.75),step=(1.75,2.5),hard=(3,7)).items():
        q=(e>=a)&(e<b)
        for g in('capsule','set-up','hall','floor+pile','walls'):
            for nm,c in(('prompt',d<=1),('wandered',d>1)):
                h=np.histogram(ms[q&(reg==g)&c],T,weights=x['w'][q&(reg==g)&c])[0]; R.append(dict(per=p,win=n,reg=g,part=nm,**{f't{t}':v for t,v in zip(T[:-1],h)}))
R=pd.DataFrame(R); R.to_csv('where.csv',index=False); R['sum']=R[[c for c in R if c[0]=='t']].sum(axis=1)
print(R[R.win!='soft'].pivot_table(index=['per','reg'],columns=['win','part'],values='sum').round(1).to_string())
print(R[(R.reg=='capsule')&(R.per=='3He')].round(1).to_string())
