"""T1 continued: closure on synthetic angles with the production angle map, split by period, and chamber D as reference (gives d_A, d_C)."""
import sys; sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic2/distance')
from t1_joint import *
from rerun.ntof.stage3 import spline_map as SM
import glob,json
mode=sys.argv[1]; base=dict(t0=.1,t1=.5,xm=175); b6=dict(t0=.1,t1=.6,xm=150)
sh=lambda f:{k:round(float(f[k]),2) for k in('dD','dB','yD','yB','nD','nB')}
if mode=='closure':
    MP=SM.load('rerun/ntof/stage3/angle_map/angle_map_r3.json'); rng=np.random.default_rng(5)
    def inv(R,x,y,tx,ty):                          # measured from true: find t with correct(t)=true (linear)
        z=np.zeros(len(x)); o=np.ones(len(x)); c0=SM.correct_tan(MP,R,x,y,z,z); c1=SM.correct_tan(MP,R,x,y,o,o)
        return (tx-c0[0])/(c1[0]-c0[0]),(ty-c0[1])/(c1[1]-c0[1])
    for R in (sys.argv[2] if len(sys.argv)>2 else 'AC'):
        for sel in (base,b6):
            e,p=getdata(R,sel); outs=[]
            for tr in ((0,0),(3,-3),(-5,-5)):
              for k in range(4):
                e2,p2=e.copy(),p.copy()
                mx,my=inv(R,e.x.values,e.y.values,e.X.values,e.Y.values); e2['ex']=mx-e.X+rng.normal(0,.017,len(e)); e2['ey']=my-e.Y+rng.normal(0,.019,len(e))
                de=np.where(p.o==PERP[R][0],tr[0],tr[1]); L=p.L.values+de; a=np.zeros(len(p))
                for o in PERP[R]:
                    m=(p.o==o).values; c=np.polyfit(p.txt.values[m],np.clip(p.a.values[m],0,1),2); a[m]=np.polyval(c,p.txt.values[m])
                dyt=p.dy.values; tx=-a*p.s.values; ty=-a*dyt/L; mx,my=inv(R,p.xr.values,p.yr.values,tx,ty)
                mx+=rng.normal(0,.02,len(p)); my+=rng.normal(0,.02,len(p)); p2['tx']=mx*p.s.values; p2['ty']=my; p2['a']=-p2.tx; p2['b']=-p2.ty; p2['dy']=dyt+rng.normal(0,.5,len(p))
                f,_=fit(R,sel,dt=(e2,p2)); outs.append([f['dD']-tr[0],f['dB']-tr[1]])
            q=np.array(outs); print('closure',R,sel['t1'],'returned-true dD %.2f sd %.2f  dB %.2f sd %.2f; sum %.2f sd %.2f'%(q[:,0].mean(),q[:,0].std(),q[:,1].mean(),q[:,1].std(),q.sum(1).mean(),q.sum(1).std()),flush=True)
if mode=='period':
    for R in 'AC':
        e,p=getdata(R,b6); run=p.run.astype(str).str.replace('run_','').astype(int)
        for lab,m in (('runs 80-103',run<=103),('105-134',(run>103)&(run<=134)),('136-147',(run>134)&(run<149)),('149',run==149),('151-159',run>149),('even day half',(np.arange(len(p))%2==0))):
            f,_=fit(R,b6,dt=(e,p[m.values if hasattr(m,'values') else m]),ls=30.); print('period',R,lab,sh(f),flush=True)
if mode=='D':
    d=pd.read_parquet(D+'cache/pair_DB.parquet'); d=d[d.x_quality_ok&d.y_quality_ok&d.y_quality_ok_o&d.x_quality_ok_o]
    ur=G.U_HAT['D']; P=d[['p0_x','p0_y','p0_z']].to_numpy(float); Q=d[['p0_x_o','p0_y_o','p0_z_o']].to_numpy(float); S=G.STRIP_DIST['B']+G.STRIP_DIST['D']
    X=(P-Q)@ur/S; Y=(P-Q)[:,1]/S; tx=d.tanx_nomap.values; ty=d.tany_nomap.values; ok=(abs(tx-X)<.12)&(abs(ty-Y)<.12)&(abs(X)<.6)&(abs(Y)<.6)
    pd.DataFrame(dict(x=d.x_local.values,y=P[:,1],X=X,Y=Y,ex=tx-X,ey=ty-Y))[ok].to_parquet(D+'cache/ac_D_nomap.parquet'); print('B-D lines',ok.sum())
    for nm,s,k in (('base',base,{}),('t<.6 x<150',b6,{}),('t<.6 x<175',dict(t0=.1,t1=.6,xm=175),{}),('t<.6 x<150 hs200',b6,dict(hs=200)),('t<.6 la30',b6,dict(la=30.)),('t<.6 ls300',b6,dict(ls=300.)),('t<.6 common',b6,dict(common=True)),('t<.7 x<150',dict(t0=.1,t1=.7,xm=150),{})):
        f,_=fit('D',s,**k); print('ref D: dA(=dD col) dC(=dB col)',nm,sh(f),'sum',round(f['dD']+f['dB'],2),flush=True)
    dt=getdata('D',b6); rng=np.random.default_rng(1); b=np.array([[f[k] for k in('dD','dB')] for f in (fit('D',b6,rng=rng,dt=dt)[0] for _ in range(20))]); print('boot',b.std(0).round(2),'sum',b.sum(1).std().round(2))
