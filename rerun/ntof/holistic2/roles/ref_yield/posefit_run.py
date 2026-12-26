import sys,pickle; from posefit import *
dat=pickle.load(open('cache/dat.pkl','rb')); O=[]; part=sys.argv[1]
def pseudo(src,arms,seed,files=None,extra=0.,wq=None,trig=(.285,3.2)):
    M=Model(arms,src,1,seed,trig,files=files,extra=extra,ref=C0 if src=='q10' else dict(x=-12.2,y=-35.,z=-5.7,ax=-.082,az=.097,bx=-6.2,bz=-5.7)); r=M.ref; q=wq or (r['x'],r['z'],r['ax'],r['az'],r['bx'],r['bz']); return {a:M.curve(a,q) for a in arms}
if part=='closure':
    M=Model('ACD',files=(0,1,2),copies=2)
    O.append(show('truth (10,4.5), other half',fit(M,pseudo('q10','ACD',51,(3,4,5)))))
    O.append(show('  start (4,0)',fit(M,pseudo('q10','ACD',51,(3,4,5)),start=(-11,-5,-.1,.05,-7,-5))))
    O.append(show('  extra scatter 10 mm in data',fit(M,pseudo('q10','ACD',52,(3,4,5),extra=10.))))
    O.append(show('truth (6,0) caps',fit(M,pseudo('q6','ACD',53))))
    O.append(show('truth (12,6) reweighted',fit(M,pseudo('q10','ACD',54,(3,4,5),wq=(-15.2,-8.1,-.02,.111,-3.2,-2.1)))))
    O.append(show('truth (6,0) reweighted',fit(M,pseudo('q10','ACD',55,(3,4,5),wq=(-15.2,-8.1,-.02,.111,-9.2,-8.1)))))
    O.append(show('truth (10,4.5), with B',fit(Model('ACDB',files=(0,1,2)),pseudo('q10','ACDB',56,(3,4,5)))))
if part=='data':
    M=Model('ACDB',copies=2)
    O.append(show('data A C D',fit(M,dat,arms='ACD'))); O.append(show('  start (12,6)',fit(M,dat,arms='ACD',start=(-16,-9,-.01,.13,-4,-3)))); O.append(show('data A C D B(offset free)',fit(M,dat)))
    R=Rate(); print('decays needed at the reference pose',{a:round(v) for a,v in R.N((-15.2,-8.1,-.02,.111,-5.2,-3.6)).items()}); z=fit(M,dat,rate=R); O.append(show('data + arm rates',z)); print('   N at the joint pose',{a:round(v) for a,v in R.N(z[0]).items()}); pickle.dump(z,open('cache/joint.pkl','wb'))
    z=fit(M,dat,arms='ACD',rate=R); O.append(show('A C D + arm rates',z)); print('   N',{a:round(v) for a,v in R.N(z[0]).items()})
pd.DataFrame(O).to_csv(f'posefit_{part}.csv',index=False)
