import json; from fit import *; from ntof_scint_stack import ana
TT=pd.read_csv('wall_bars_odd.csv'); O=[];A=[]; FULL=[]; rng=np.random.default_rng(5); ang={}
q68=lambda x:float(np.quantile(x,.68))
for a in 'ABCD':
    d=sel(a); F=fit(d,a); T=TT[TT.arm==a].reset_index(drop=True)
    F['lr0_err']=abs(T.lr0-T.lr0_even)/2; F['lr_slope_err']=abs(T.lr_slope-T.lr_slope_even)/2; F['dt0_err']=abs(T.dt0-T.dt0_even)/2; F['err_mm']=(1/((F.lr_slope/F.lr_rms)**2+F.dt_core*(F.dt_slope/F.dt_rms)**2))**.5; FULL.append(F.drop(columns=['LL']))
    t=d[d.blk%2==0]; arg=(TT,a,t.grp,t.a1,t.a2,t.t1,t.t2,t.run); v,e,p=wb.position(*arg,u=t.uw); v0,e0,_=wb.position(*arg); vl,_,_=wb.position(*arg,u=t.uw,time=False); g=old(d,(d.blk%2==1).to_numpy(),None)['lr'][(d.blk%2==0).to_numpy()]
    vw=t.vw.to_numpy(float); uw=t.uw.to_numpy(float); db=abs((uw+225)%25-12.5); de=np.abs(uw[:,None]-ana.WALL_EDGES).min(1); s=SIG[a]
    sub=lambda x:round((x*x-s*s)**.5,1); al=np.ones(len(t),bool)
    for nm,m in (('all',al),('inside bar (<4 mm)',db<4),('near bar edge (>9 mm)',db>9),('>25 mm from group border',de>25)):
        O.append(dict(arm=a,sel=nm,n=int(m.sum()),group_light=round(rs((g-vw)[m]),1),bar_light=round(rs((vl-vw)[m]),1),bar_light_time=round(rs((v-vw)[m]),1),bar_light_time_minus_track=sub(rs((v-vw)[m])),notrack_light_time=round(rs((v0-vw)[m]),1)))
    pull=(v-vw)/np.hypot(e,s); print(a,'pull robust %.2f rms(<5) %.2f'%(rs(pull),np.std(pull[abs(pull)<5])),'stability over run blocks (median resid, 6 blocks):',[round(float(np.median((v-vw)[(t.blk//6)==k])),1) for k in range(6) if ((t.blk//6)==k).sum()>500])
    # direction from the known capsule to the wall hit, against the direction from the capsule to the chamber hit
    uc,vc=ana.CAPSULE_UV[a]; w=239.6 if a in 'AC' else 239.1; Lw=w+92.4; n=lambda x:x/np.linalg.norm(x,axis=1)[:,None]; un=t.v.to_numpy(float)
    # chamber hit position = capsule-to-wall point with the chamber slope removed: u from uw is wall; use the strip plane point
    us=(uw-0-92.4*t.tx.to_numpy(float)); D=n(np.c_[us-uc,un-vc,np.full(len(t),w)]); 
    if len(TT): 
        ug=-175+100.*t.grp.to_numpy(); r={}
        for nm,vv in (('wall, height from light and time',np.clip(v0,-250,250)),('wall, height not used',np.zeros(len(t)))):
            E=n(np.c_[ug-uc,vv-vc,np.full(len(t),Lw)]); an=np.degrees(np.arccos(np.clip((D*E).sum(1),-1,1))); dx=np.degrees(np.arctan((ug-uc)/Lw)-np.arctan((us-uc)/w)); dy=np.degrees(np.arctan((vv-vc)/Lw)-np.arctan((un-vc)/w)); r[nm]=dict(space68=round(q68(an),1),across_rms=round(dx.std(),1),along_rs=round(rs(dy),1))
            ang[(a,nm)]=(D,E)
        print('  ',r)
        A.append(dict(arm=a,**{f'{k}|{x}':y for k,z in r.items() for x,y in z.items()}))
ax=dict(A=([1,0,0],[0,0,1]),B=([0,0,1],[1,0,0]),C=([-1,0,0],[0,0,-1]),D=([0,0,-1],[-1,0,0]))   # u axis, outward axis: orthogonal set, enough for the angle error
def glob(D,a,): U,N=map(np.array,ax[a]); return D[:,:1]*U+D[:,1:2]*np.array([0,1,0])+D[:,2:]*N
nm='wall, height from light and time'
for a,b in (('A','C'),('A','B'),('C','D'),('B','D')):
    i=rng.integers(0,len(ang[a,nm][0]),200000); j=rng.integers(0,len(ang[b,nm][0]),200000); th=lambda x,y:np.degrees(np.arccos(np.clip((x*y).sum(1),-1,1))); tr=th(glob(ang[a,nm][0][i],a),glob(ang[b,nm][0][j],b)); one=th(glob(ang[a,nm][0][i],a),glob(ang[b,nm][1][j],b)); two=th(glob(ang[a,nm][1][i],a),glob(ang[b,nm][1][j],b)); print('opening angle error, 68 % half width',a,b,'one wall %.1f  two walls %.1f deg'%(q68(abs(one-tr)),q68(abs(two-tr)))); A.append(dict(arm=a+b,one=q68(abs(one-tr)),two=q68(abs(two-tr))))
O=pd.DataFrame(O); O.to_csv('errors.csv',index=False); print(O.to_string(index=False)); pd.concat(FULL).round(6).to_csv('wall_bars.csv',index=False); json.dump(A,open('angles.json','w'),indent=0)
