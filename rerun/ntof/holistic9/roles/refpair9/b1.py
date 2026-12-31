"""height of the capsule, own estimator: image of heights on the capsule plane (1D), background |miss| 45-90 mm subtracted in data and simulation alike, simulation weighted to the rows of the chamber seen in the data; no free row efficiency, no 2D template.
 quantiles q20..q80, two half-height edges, mean within +-70 mm; captures = early minus k x late, k free in a 1D fit"""
src=open('../heights/h1.py').read(); pre=src[:src.index("os.chdir(HERE); out=[]")]; pre=pre.replace('HERE=os.getcwd()',"HERE='/media/ucla/work/ntof_pass2/holistic9/refpair9'"); exec(pre); os.chdir(HERE)
RB=np.arange(-190,191,20.); HB=np.arange(-160,121,5.); hc=(HB[1:]+HB[:-1])/2
def img(row,h,m,wt,rw=None):
    """background-subtracted image; rw = target rows (n per row)"""
    s=m<15; b=(m>45)&(m<90); r=np.digitize(row,RB)-1; ok=(r>=0)&(r<len(RB)-1); w=np.array(wt,float)
    if rw is not None: n=np.bincount(r[ok&s],w[ok&s],len(RB)-1); f=np.where(n>0,rw/np.maximum(n,1e-9),0); w=w*np.where(ok,f[r.clip(0,len(f)-1)],0)
    a=np.histogram(h[ok&s],HB,weights=w[ok&s])[0]; c=np.histogram(h[ok&b],HB,weights=w[ok&b])[0]/3; return a-c,a+c/3
def rows(row,m): return np.histogram(row[m<15],RB)[0].astype(float)
def ests(a):
    k=np.abs(hc+30)<75; c=np.cumsum(np.r_[0,a[k]]); c/=c[-1]; e=np.r_[hc[k]-2.5,hc[k][-1]+2.5]; q=[np.interp(x,c,e) for x in (.2,.35,.5,.65,.8)]
    s=np.convolve(a,[.25,.5,.25],'same'); p=s.max(); i=s.argmax(); up=np.interp(p/2,s[i:][::-1],hc[i:][::-1]); lo=np.interp(p/2,s[:i+1],hc[:i+1]); return np.array(q+[lo,up,(a[k]*hc[k]).sum()/a[k].sum()])
def data(a): D=CT.load('pass1',(a,)); l=D[D.ms>=40]; x0=CT.crossing(l.pos,l.disp)[0]; D['m']=(D.pos+D.disp-x0).abs(); return D[D.wall] if a=='D' else D
NAME=['q20','q35','q50','q65','q80','low edge','high edge','mean']; G2=np.arange(-14,15,2.); rr=np.random.default_rng(3)
def solve(I0,simf):  # shift d such that the estimator of the simulation at -35+d equals the data
    E=np.array([ests(simf(d)) for d in G2]); o=ests(I0); out=[]
    for i in range(8): p=np.polyfit(E[:,i],G2,1); out.append(np.polyval(p,o[i]))
    return -35+np.array(out)
S={}
for a in 'AC': S[a]=(simh(b12,a,3),simh(cap,a,6))
exec('import glob\n'+open('../heights/h2.py').read().split("# D\n")[1].split("d['m']=")[0].replace('L=[]; import glob','L=[]')); d['m']=(d.x-np.median(d.x[(d.x+10).abs()<40])).abs(); S['D']=(d,None)
res=[]
for a in 'ACD':
    D=data(a); late=D[(D.ms>=40)&(D.ms<75)]; b,c=S[a]; ar=lambda z:(z.p0_y.to_numpy(float),z.hgt.to_numpy(float),z.m.to_numpy(float))
    def one(L,wb,sel=None):
        y,h,m=ar(L); I,_=img(y,h,m,np.ones(len(y))); R=rows(y,m); return solve(I,lambda d:img(b.v.to_numpy()+d,b.h.to_numpy()+d,b.m.to_numpy(),wb,R)[0])
    base=one(late,b.wt.to_numpy()); B_=[]
    u,inv=np.unique(b.tag,return_inverse=True)
    for _ in range(8): L=late.iloc[rr.integers(0,len(late),len(late))]; B_.append(one(L,b.wt.to_numpy()*rr.poisson(1,len(u))[inv]))
    print(a,'12B',dict(zip(NAME,base.round(1))),'err',np.std(B_,0,ddof=1).round(1),flush=True)
    for nm,k in (('|y|<100',late.p0_y.abs()<100),('upper',late.p0_y>0),('lower',late.p0_y<0),('no weight',None)):
        if k is None: w0=np.ones(len(b)); print('   beam not weighted',one(late,w0).round(1)); continue
        L=late[k]; bk=b.v; y,h,m=ar(L); I,_=img(y,h,m,np.ones(len(y))); R=rows(y,m); print('   rows',nm,solve(I,lambda d:img(b.v.to_numpy()+d,b.h.to_numpy()+d,b.m.to_numpy(),b.wt.to_numpy(),R)[0]).round(1))
    res.append((a,'12B',np.median(base),base.std(),np.std(B_,0,ddof=1).mean()))
    if c is None: continue
    for lo,hi in ((4,12),(4,8),(8,12)):
        def cp(E,L,wc,full=False):
            y,h,m=ar(E); I,V=img(y,h,m,np.ones(len(y))); R=rows(y,m); yl,hl,ml=ar(L); T,VT=img(yl,hl,ml,np.ones(len(yl)),R); k=np.abs(hc+35)<85; X2=[]
            for q in np.arange(-16,17,2.):
                C=img(c.v.to_numpy()+q,c.h.to_numpy()+q,c.m.to_numpy(),wc,R)[0]; A=np.c_[T[k],C[k]]; w=1/np.sqrt(np.maximum(V[k],1)); x,*_=np.linalg.lstsq(A*w[:,None],I[k]*w,rcond=None); X2.append((((I[k]-A@x)*w)**2).sum())
            i=min(max(int(np.argmin(X2)),2),len(X2)-3); g=np.arange(-16,17,2.); p=np.polyfit(g[i-2:i+3],X2[i-2:i+3],2); return -35-p[1]/2/p[0],min(X2)/(k.sum()-3)
        E=D[(D.ms>=lo)&(D.ms<hi)]; v=cp(E,late,c.wt.to_numpy()); uu,iv=np.unique(c.tag,return_inverse=True); bs=[cp(E.iloc[rr.integers(0,len(E),len(E))],late,rr.poisson(1,len(uu))[iv].astype(float))[0] for _ in range(8)]; print('  captures',lo,hi,'%.1f +- %.1f chi2/dof %.1f'%(v[0],np.std(bs,ddof=1),v[1]),flush=True); res.append((a,f'cap{lo}-{hi}',v[0],0,np.std(bs,ddof=1)))
pd.DataFrame(res,columns=['arm','what','y','spread_estimators','e_boot']).to_csv('heights_own.csv',index=False)
