from fit2 import *; import single as S
m=pd.read_parquet('ac.parquet'); w=m[['rxa','rya','rxc','ryc']].abs().max(axis=1)
for lab,k in(('w<.025',m.cos&(w<.025)),('w .025-.05',m.cos&(w>.025)&(w<.05)),('one track per chamber',m.cos&(w<.05)&(m.ntr==2)),('missing capsule by 60',m.cos&(w<.05)&((m.p0_x_a-m.sx*m.p0_z_a+15).abs()>60))):
    study(lab,*counts(m[k],NX))
# nested: flat 7 -> real skyline
E,W=counts(load('off'),NX); ks=np.arange(-.4,1.61,.2); v=[]
for k in ks:
    h=np.where(sky['az']<180,sky['sky'],7+k*(sky['sky']-7)); X=np.where(sky['el'][None,:]<h[:,None],1e7,0.)+sky['near']; e,F=flux(dict(az=sky['az'],el=sky['el'],X=X,near=sky['near'])); v.append(best(Model(F,e),E,W,NX).fun)
print('kappa (0 flat 7, 1 real)',para(ks,v),np.round(v,1)); R['kappa']=dict(zip(('v','e'),map(float,para(ks,v))))
json.dump(R,open('fit3.json','w'),indent=1)
d=json.load(open('single.json'))
for a in 'AD': E,W=np.array(d[a]['E']),np.array(d[a]['W']); r=lambda x:x.reshape(5,2,9).sum(1); print(a,'far/own by sx, el\n',np.round(r(W)/r(E),2))
