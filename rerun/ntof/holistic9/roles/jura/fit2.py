from fit import *; import sys
M=models(); R={}
def scale(k,cache={}):
    if k not in cache:
        X=np.where(sky['el'][None,:]<k*sky['sky'][:,None],1e7,0.)+sky['near']; e,F=flux(dict(az=sky['az'],el=sky['el'],X=X,near=sky['near'])); cache[k]=Model(F,e)
    return cache[k]
def para(x,v):                                              # parabola near the minimum -> centre, error
    x,v=np.array(x,float),np.array(v,float); k=v<v.min()+8; 
    if k.sum()<3: k=np.argsort(v)[:3]
    a,b,c=np.polyfit(x[k],v[k],2); return -b/2/a,1/np.sqrt(a) if a>0 else np.nan
def study(name,E,W,mm=M['real'],full=True):
    d=dict(n=int(E.sum()+W.sum())); r=best(mm,E,W,NX); d.update(real=r.fun,dh=r.x[0],floor=abs(r.x[1]))
    d['real_nooffset']=best(mm,E,W,NX,usedh=False).fun
    rr=np.arange(-24,27,4.); v=[best(mm,E,W,NX,rot=x).fun for x in rr]; d['rot'],d['rot_e']=para(rr,v)
    x=np.arange(-6,6.1,1.); v=[minimize(lambda q:nll([z,q[0],1.1],mm,E,W,NX,1.1),[.5],method='Nelder-Mead',options=dict(xatol=.02,fatol=.01)).fun for z in x]; d['dh'],d['dh_e']=para(x,v)
    if full:
        d['soil']=best(M['soil'],E,W,NX).fun; d['open_offset_only']=best(M['open'],E,W,NX,usef=False).fun; d['flat7']=best(M['flat7'],E,W,NX).fun; d['UD']=best(mm,E,W,NX,mir='UD').fun; d['EW']=best(mm,E,W,NX,mir='EW').fun; d['NS']=best(mm,E,W,NX,mir='NS').fun
        lam=np.arange(0,1.31,.1); v=[]
        for l in lam: v.append(best(Model(l*M['real'].F+(1-l)*M['soil'].F,mm.e),E,W,NX).fun)
        d['lam'],d['lam_e']=para(lam,v); ks=[.5,.7,.8,.9,1.,1.1,1.2,1.3]; v=[best(scale(k),E,W,NX).fun for k in ks]; d['k'],d['k_e']=para(ks,v)
    print(name,{k:round(float(v),2) for k,v in d.items()},flush=True); R[name]={k:float(v) for k,v in d.items()}; return d
if __name__=='__main__':
    S={}
    for k in('off','kink','beam','beam_not'): S[k]=counts(load(k),NX); 
    for k in('off','beam','kink','beam_not'): study(k,*S[k])
    ind=[S['beam'][i]+S['beam_not'][i]+S['kink'][i] for i in(0,1)]; study('independent',*ind); al=[ind[i]+S['off'][i] for i in(0,1)]; study('all',*al)
    c=load('off'); tg=pd.factorize(c.tag)[0]; 
    for h in(0,1): study('off half %d'%h,*counts(c[tg%2==h],NX),full=False)
    c['r1']=c.run_a.astype(str)=='run_149'; study('run_149',*counts(c[c.r1],NX),full=False); study('not run_149',*counts(c[~c.r1],NX),full=False)
    # systematics on beam-off
    E,W=S['off']
    for lab,kw in(('Emin .15',dict(Emin=.15)),('Emin 1',dict(Emin=1.)),('soil x.5',dict(lip=.5)),('soil x1.5',dict(lip=1.5)),('wall x2',dict(wall=235.)),('no wall',dict(wall=5.)),('smear 10 mrad',dict(res=.01))): e,F=flux(sky,**kw); study(lab,E,W,Model(F,e),full=False)
    json.dump(R,open('fit2.json','w'),indent=1)
