import fit; from fit import *; from scipy.ndimage import gaussian_filter
e,F=flux(sky); M=Model(F,e); E,W=counts(load('off'),NX); out={}
def fl(h,east): 
    a=sky['az']; X=np.where(sky['el'][None,:]<np.where(a<180,sky['sky'] if east else 2.,h)[:,None],1e7,0.)+sky['near']; e,F=flux(dict(az=a,el=sky['el'],X=X,near=sky['near'])); return Model(F,e)
v={h:round(best(fl(h,True),E,W,NX).fun,1) for h in(4,5,5.5,6,6.5,7,8)}; print('flat west, real east',v); print('real',best(M,E,W,NX).fun)
A0=fit.ACC.copy()
for c in(-.03,.1,.3):                                       # floor intensity changes with elevation: f(el)=f0(1+c el[deg]) -> same as dividing the flux
    M2=Model(F/np.maximum(1+c*np.maximum(e,0),.2),e); S=Model(flux(sky,flat=True)[1]/np.maximum(1+c*np.maximum(e,0),.2),e); rr=np.arange(-12,17,4.); q=[best(M2,E,W,NX,rot=x).fun for x in rr]; r=best(M2,E,W,NX); print('floor slope',c,'real %.1f dh %.2f f %.2f'%(r.fun,r.x[0],abs(r.x[1])),'soil %.1f'%best(S,E,W,NX).fun,'rot',np.round(q,1))
# predicted and seen W/E per cell, 5 x 9, for the page and the figure
N5=np.array([-.5,-.3,-.1,.1,.3,.5]); E5,W5=counts(load('off'),N5); r=best(M,E,W,NX); P=pred(M,r.x[0],abs(r.x[1]),1.1,N5); so=Model(flux(sky,flat=True)[1],e); r2=best(so,E,W,NX); Q=pred(so,r2.x[0],abs(r2.x[1]),1.1,N5); Pn=pred(M,0,0,1.1,N5)
g=np.zeros((2,360,40)); 
c=load('off'); az=(np.degrees(np.arctan2(np.sign(c.sy),c.sx*np.sign(c.sy)))+1.1)%360
json.dump(dict(EB=EB.tolist(),NX=N5.tolist(),E=E5.tolist(),W=W5.tolist(),ratio_real=(P[1]/P[0]).tolist(),ratio_soil=(Q[1]/Q[0]).tolist(),ratio_nofloor=(Pn[1]/Pn[0]).tolist(),sky=dict(az=sky['az'].tolist(),el=np.round(sky['sky'],3).tolist(),km=(sky['skyd']/1e3).tolist())),open('cells.json','w'))
# fine map: W / mirrored E in 5 deg x 1.5 deg
ab=np.array([242,250,256,262,267,272,277,282,288,294,302])
elb=np.array([0,1.5,3,4.5,6,7.5,9,10.5,12,14,17,20.]); w=np.histogram2d(az[az>180],c.el[az>180],[ab,elb])[0]; m=(180+2*1.1-az)%360   # mirror of the east line: same sx
m=((360-(az-1.1))%360+0)  # hall azimuth a -> E with same sx and opposite sy: a_E = a_W-180 with north sign flipped -> 540-a... check below
sx=c.sx; zW=c.sy<0; zE=c.sy>0; aW=lambda s:(np.degrees(np.arctan2(-1.,-s))+1.1)%360
w=np.histogram2d(aW(sx[zW]),c.el[zW],[ab,elb])[0]; q=np.histogram2d(aW(sx[zE]),c.el[zE],[ab,elb])[0]; print(np.round(w/q,2)); json.dump(dict(az=ab.tolist(),el=elb.tolist(),W=w.tolist(),E=q.tolist()),open('map.json','w'))
