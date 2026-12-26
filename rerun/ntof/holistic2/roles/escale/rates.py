"""rates.py -- 12B triggers per 1000 capsule decays in each bar with the calibration of scint_cal (posed capsule, all of time) and the decays per 7e12 p needed for the measured 40-74 ms rate per arm; the same with the scale up / down by its error. -> rates.csv"""
from ll import *; from scint_cal import *
a,n=sim('b12_[0-9]'); I={0:3,1:1,2:0,3:2}; Y=dict(A=25.3,B=25.1,C=24.7,D=26.2); R=[]     # yield, 40-74 ms scaled to t = 0, per 7e12 p
for g,q in ((k,a[a[:,1]==k]) for k in range(4)):
    arm=ARM[I[g]]; rng=np.random.default_rng(3)
    for nm,sc in(('nominal',1.),('up',None),('down',None)):
        s=1. if sc else (1+.025*(1 if nm=='up' else -1)); ok,p,w=triggers(q[:,[3,10]],q[:,[17,20,23,26]],arm,rng,scale=s); N=ok.sum()/n*1e3; R.append(dict(arm=arm,case=nm,per1000=N,err=np.sqrt(ok.sum())/n*1e3,decays=Y[arm]/N*1e3))
    old=(q[:,3]>0)
R=pd.DataFrame(R); R.to_csv(H+f'rates_{POSE}.csv',index=False); print(R.round(2).to_string()); q=R[R.case=='nominal'].set_index('arm'); print('decays per arm',q.decays.round(0).to_dict(),'mean %.0f rms %.1f %%'%(q.decays.mean(),100*q.decays.std()/q.decays.mean()),'sum',Y and sum(Y.values())/q.per1000.sum()*1e3)

for f,l in((1.,'capsule only'),(1-.154,'15.4 % of the triggers from outside the capsule subtracted (yield, outside.csv)')): d=q.decays*f; print(POSE,l,d.round(0).to_dict(),'mean %.0f, (A+D)/(B+C) %.2f'%(d.mean(),(d.A+d.D)/(d.B+d.C)))
