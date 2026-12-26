"""posefit_sys.py -- variations of the pose fit. part 1: data; part 2: closure with the extra angle spread on both sides and with swapped samples."""
import sys,pickle; from posefit import *
dat=pickle.load(open('cache/dat.pkl','rb')); O=[]; X=dict(A=8.6,C=10.9,D=9.5,B=10.); R6=dict(x=-12.2,y=-35.,z=-5.7,ax=-.082,az=.097,bx=-6.2,bz=-5.7); R=Rate(); part=sys.argv[1]
def pr(z): print('      N',{a:round(v) for a,v in R.N(z[0]).items()},flush=True)
if part=='1':
    M=Model('ACDB',copies=2,extra=X)
    z=fit(M,dat); O.append(show('extra spread, tracks',z)); pr(z); pickle.dump(z,open('cache/x_tracks.pkl','wb')); z=fit(M,dat,arms='ACD'); O.append(show('extra spread, tracks ACD',z)); z=fit(M,dat,rate=R); O.append(show('extra spread, tracks+rates',z)); pr(z); pickle.dump(z,open('cache/x_joint.pkl','wb'))
    z=fit(M,dat,rate=R,start=(-12,-6,-.08,.1,-7,-6)); O.append(show('  other start',z)); 
    for n,kw in(('background x0.5',dict(fbg={k:v*.5 for k,v in FBG.items()})),('background x1.5',dict(fbg={k:v*1.5 for k,v in FBG.items()})),('beam 1.2 x wider',dict(wid=1.2)),('extra spread x0.7',dict(extra={k:v*.7 for k,v in X.items()})),('extra spread x1.3',dict(extra={k:v*1.3 for k,v in X.items()})),('caps sample as model',dict(src='q6',ref=R6))):
        M=Model('ACDB',**{**dict(copies=2,extra=X),**kw}); O.append(show('  '+n,fit(M,dat))); O.append(show('  '+n+' +rates',fit(M,dat,rate=R)))
else:
    def pseudo(src,seed,files=None,wq=None,extra=X,wid=1.): M=Model('ACDB',src,1,seed,files=files,extra=extra,wid=wid,ref=C0 if src=='q10' else R6); r=M.ref; q=wq or tuple(r[k] for k in('x','z','ax','az','bx','bz')); return {a:M.curve(a,q) for a in 'ACDB'}
    for k,(f1,f2) in enumerate((((0,1,2),(3,4,5)),((3,4,5),(0,1,2)),((0,2,4),(1,3,5)))):
        M=Model('ACDB',files=f1,copies=2,extra=X,seed=k); M0=Model('ACDB',files=f1,copies=2,seed=k)
        for t,w in(((10,4.5),(-5.2,-3.6)),((12,6),(-3.2,-2.1)),((6,0),(-9.2,-8.1))):
            d=pseudo('q10',60+10*k+t[0],f2,(-15.2,-8.1,-.02,.111)+w); O.append(show(f'truth {t} split {k}',fit(M,d)))
            if k<2: O.append(show(f'truth {t} split {k} fit w/o extra',fit(M0,d)))
    M=Model('ACDB',copies=2,extra=X)
    for s in(81,82): O.append(show('truth caps (6,0)',fit(M,pseudo('q6',s))))
    M=Model('ACDB','q6',2,extra=X,ref=R6); O.append(show('caps model, truth (10,4.5)',fit(M,pseudo('q10',83))))
pd.DataFrame(O).to_csv(f'posefit_sys{part}.csv',index=False)
