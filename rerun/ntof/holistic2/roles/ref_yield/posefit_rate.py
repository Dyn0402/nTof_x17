import pickle; from posefit import *
dat=pickle.load(open('cache/dat.pkl','rb')); O=[]; M=Model('ACDB',copies=2)
R=Rate(); print('decays needed at the reference pose',{a:round(v) for a,v in R.N((-15.2,-8.1,-.02,.111,-5.2,-3.6)).items()},flush=True)
class RO:
    pass
for n,arms in(('data ACDB + arm rates','ACDB'),('data ACD + arm rates','ACD')):
    z=fit(M,dat,arms=arms,rate=R); O.append(show(n,z)); print('   N',{a:round(v) for a,v in R.N(z[0]).items()},flush=True); pickle.dump(z,open(f'cache/joint_{arms}.pkl','wb'))
R.err=.10; z=fit(M,dat,rate=R); O.append(show('  arm rates 10 %',z)); print('   N',{a:round(v) for a,v in R.N(z[0]).items()})
pd.DataFrame(O).to_csv('posefit_rate.csv',index=False)
