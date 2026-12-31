from fit import *; from fit2 import scale,para
t=pd.read_parquet('../scout9/tr.parquet',columns=['tag','arm','event_id','d_x','d_y','d_z','chi2dof_x','chi2dof_y','point_like','low_charge','x_local','y_local'])
R=pd.read_csv('../scout9/cos_tags2.csv').set_index('tag'); t['tag']=t.tag.astype(str); t=t[t.tag.isin(R.index[R.clean])]
m=pd.read_parquet('ac.parquet',columns=['tag','event_id','cos']); m=m[m.cos]; t['n']=t.groupby(['tag','event_id']).arm.transform('size')
u=t[(t.n==1)&(t.arm!='B')&~t.point_like.fillna(False).astype(bool)&~t.low_charge.fillna(False).astype(bool)]
print('skyline by az',{a:round(float(sky['sky'][a%360]),1) for a in range(-30,211,10)})
NAZ={'A':90.,'C':270.,'D':0.}; GE=(.3+0*SX)/(1+SX**2+SY**2)**1.5
def pr(M,d,f,rot,arm):
    o=[]
    for s in(0,1):
        sg=1-2*s; t_=SY-sg*d                               # own side: sg=+1; SX: slope sideways per outward, towards (normal+90 deg)
        az=NAZ[arm]+(0 if s==0 else 180)+np.degrees(np.arctan(SX*sg))*(1 if s==0 else 1)
        o.append(np.histogram2d(SX.ravel(),EL.ravel(),[NX,EB],weights=((M.I(az+rot,np.degrees(np.arctan(t_/np.hypot(1,SX))))+f)*GE).ravel())[0])
    return o
def fitit(M,E,W,arm,rot=1.1):
    def L(p):
        a,b=pr(M,p[0]/100,abs(p[1]),rot,arm); q=np.clip(b/(a+b),1e-6,1-1e-6); n=E+W; k=n>0
        with np.errstate(divide='ignore',invalid='ignore'): s=np.where(W>0,W*np.log(W/n/q),0)+np.where(E>0,E*np.log(E/n/(1-q)),0)
        return 2*s[k].sum()
    b=min((minimize(L,x,method='Nelder-Mead',options=dict(xatol=.01,fatol=.01)) for x in([0.,1.],[.5,3.],[-.5,3.])),key=lambda r:r.fun); return b.fun,b.x[0]*10,abs(b.x[1])
if __name__=='__main__':
    M=models(); SR={}
    for arm in 'ACD':
        d=u[u.arm==arm]; n=np.radians(NAZ[arm]); no,ea=np.cos(n),np.sin(n); out=d.d_x*no+d.d_z*ea; side=d.d_x*(-ea)+d.d_z*no     # x north, z east; side = towards azimuth+90
        c=pd.DataFrame(dict(sx=side/out,sy=d.d_y/out)).astype(float); c['el']=np.degrees(np.arctan(c.sy.abs()/np.hypot(1,c.sx))); E,W=counts(c,NX)
        print(arm,'single',len(c),'own',E.sum(0).astype(int),'far',W.sum(0).astype(int),'ratio far/own',np.round(W.sum(0)/E.sum(0),2))
        g={k:tuple(round(float(v),2) for v in fitit(M[k],E,W,arm)) for k in('real','soil','open','flat7')}; rr=np.arange(-30,33,10); v=[fitit(M['real'],E,W,arm,x)[0] for x in rr]; print('   chi2, tan offset mrad, floor:',g,' rot',np.round(para(rr,v),1),np.round(v,1),flush=True); SR[arm]=dict(fits=g,rot=para(rr,v),E=E.tolist(),W=W.tolist())
    json.dump(SR,open('single.json','w'))
