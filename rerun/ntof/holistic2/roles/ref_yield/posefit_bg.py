from posefit import *; import pickle
dat=pickle.load(open('cache/dat.pkl','rb')); X=dict(A=8.6,C=10.9,D=9.5,B=10.); R=Rate(); O=[]
for s in(.25,): 
    M=Model('ACDB',copies=2,extra=X,fbg={k:v*s for k,v in FBG.items()}); O.append(show(f'background x{s} +rates, start B',fit(M,dat,rate=R,start=(-15,-9,-.045,.155,-4.5,-2)))); O.append(show(f'background x{s} tracks, start B',fit(M,dat,start=(-15,-9,-.045,.155,-4.5,-2))))
pd.DataFrame(O).to_csv('posefit_bg.csv',index=False)
