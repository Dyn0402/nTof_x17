from capfit import *
rng=np.random.default_rng(1); out=[]
for tag in (sys.argv[1],):
    cam=load(tag)
    for sg in (.7,1.,1.6,2.2):
        A=edges(sg)
        for use in ((0,1,2,3),(0,1,3),(1,2,3),(0,3),(1,3)):
            for drop in (0,1):
                B=A.copy(); 
                if drop: B=B[~((B[:,0]==0)&(B[:,2]>1095)&(B[:,3]>2725))]   # lower right bulge of photo 1 removed
                x,r,y,t,D,a=fit(cam,B,use); R=2*x[4:]; out.append((*R,np.sqrt((r**2).mean()),x[0],x[1]))
o=np.array(out); print('n',len(o)); print('OD at y=-52,-42,-32,-22: median',np.median(o[:,:4],0).round(2),'sd',o[:,:4].std(0).round(2)); m=o[:,:4].mean(1); print('mean over barrel',np.median(m).round(2),'sd',m.std().round(2),'min max',m.min().round(2),m.max().round(2)); print('min station',np.median(o[:,:4].min(1)).round(2)); print('axis',np.median(o[:,5:],0).round(1),'rms px',np.median(o[:,4]).round(2))
# direct test of 23.0 mm: fix R
cam=load('skip'); A=edges(); x,r,y,t,D,a=fit(cam,A); print('mean residual if the OD were 23.0 mm (px, each side):',((D-11.5)*cam[2]/t).mean().round(2),' in px of full width',(2*(D-11.5)*cam[2]/t).mean().round(2))
