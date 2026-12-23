"""final.py ARM -- bench minus n_TOF with ONE recipe: v_ang from w = k j + smooth tan-offset field of degree 0..3 in (u,v), on both sides; box ratio from muons on beam-off noise (sim/), interpolated in T and ln(charge);
gap map g = s T^p with s fixed so that the map reproduces the measured gap on the measured tracks (each view); difference over the 50 mm cells seen on both sides; bootstrap over tracks AND map events."""
from fl import *; import gap_lines as GL, edge4lib as EL, json, sys, pandas as pd, glob
arm=sys.argv[1]; DET={'A':'3','C':'6','D':'7'}[arm]; rng=np.random.default_rng(4); F=np.arange(-200,201,50.); P0=.6
Gf={20:fitter(arm,20),32:fitter(arm,32)}; W=Path('/media/ucla/work'); kw=json.load(open(W/f'ntof_pass1/bundles/pf/{arm}_E2_cos/bundle.json'))['kw']
def off(u,v,deg): u,v=u/200,v/200; return np.stack([u**i*v**k for i in range(deg+1) for k in range(deg+1-i)],1)
def slope(j,w,u,v,deg):
    s=np.sign(np.sum((j-j.mean())*(w-w.mean()))); X=np.c_[j,off(u,v,deg)]; m=abs(j)<.5
    for _ in range(5): c=np.linalg.lstsq(X[m],s*w[m],rcond=None)[0]; r=s*w-X@c; m=(abs(j)<.5)&(abs(r)<3*1.4826*np.median(abs(r[m])))
    return c[0]
# --- ratio
E=np.linspace(0,.5,11); SM=[]
for f in sorted(glob.glob(str(H/f'sim/{arm}_g*.npz'))):
    z=np.load(f); q=float(f.split('_q')[1][:-4]); SM.append((q,{p:(abs(z['tu' if p=='x' else 'tv']),z[f'{p}_S'].astype(float),(z[f'{p}_nsig']>=5)&(z[f'{p}_ncl']==1)&(z[f'{p}_smax']<3370)) for p in 'xy'},z['gap'].mean()/z['v'].mean()*1e3))
def ratio(p,j,label):
    h=np.histogram(abs(j),E)[0]/len(j); R_=[]
    for q,o,Tt in SM:
        t,S,k=o[p]; t,S=t[k],S[k]; b=np.digitize(t,E)-1; ok=b<10; n=np.bincount(b[ok],minlength=10); pr=np.where(ok,h[b.clip(0,9)]/np.maximum(n[b.clip(0,9)],1),0); pr/=pr.sum()
        T=np.mean([Gf[20].fit(med(S[rng.choice(len(t),2500,p=pr)]))[1] for _ in range(4)]); R_.append((T,np.log(q),T/Tt,np.median(S.max(1))))
    R_=np.array(R_); A=np.c_[np.ones(len(R_)),R_[:,0]-850,np.log(R_[:,3]/1500)]; c=np.linalg.lstsq(A,R_[:,2],rcond=None)[0]; rms=np.sqrt(((R_[:,2]-A@c)**2).sum()/max(len(R_)-3,1)); return c,rms
def rat(c,T,pk): return c[0]+c[1]*(T-850)+c[2]*np.log(np.clip(pk,900,4500)/1500)
def cells(X,Y,u,v,G,i,minn):
    T=np.full((8,8),np.nan); N=np.zeros((8,8)); a,b=np.digitize(v[i],F)-1,np.digitize(u[i],F)-1
    for y in range(8):
        for x in range(8):
            k=i[(a==y)&(b==x)]; N[y,x]=len(k)
            if len(k)<minn: continue
            k=k[:700]; t=[G.fit(np.median(q[k],0))[1] for q in (X,Y)]
            if abs(t[0]-t[1])<110 and 450<np.mean(t)<1450: T[y,x]=np.mean(t)
    return T,N
def anchor(T,u,v,p):
    a,b=np.digitize(v,F)-1,np.digitize(u,F)-1; ok=(a>=0)&(a<8)&(b>=0)&(b<8); t=T[a[ok],b[ok]]; return np.nanmean(t**p)
def ev(S5):
    X,Y,u,v,ok=S5[:5]; c=EL.corr(X,Y)>.5; ok=ok&np.isfinite(u+v); X,Y,u,v,c=X[ok],Y[ok],u[ok],v[ok],c[ok]; g=c&~EL.hot(u,c)&~EL.hot(v,c); return X[g]/X[g].max(1,keepdims=True),Y[g]/Y[g].max(1,keepdims=True),u[g],v[g]
SETS={}
d=GL.load(arm); SETS['n_TOF']=dict(map=ev(EL.ntof(arm)),ns=20,**{p:dict(j=d[p]['j'],w=d[p]['w']*kw[p],u=d[p]['u'],v=d[p]['v'],S=d[p]['S'],vt=d[p]['vt']) for p in 'xy'})
B=H.parents[1]/'bench'
for f in sorted(B.glob(f'*/mx17_{DET}/col.npz'))+sorted((H.parent/'skeptic/bench').glob(f'*/mx17_{DET}/col.npz')):
    dd=f.parent; t=pd.read_parquet(dd/'bow_gate_table.parquet').reset_index(); b=json.load(open(dd/'calib_bundle/bundle.json')); z=np.load(f,allow_pickle=True)
    t=t[(t.n_tracks==1)&(t.Chi2X<1)&(t.Chi2Y<1)&(t.NClusX==4)&(t.NClusY==4)]; k=t.x_ok&(t.x_p0>200); ox=np.median((t.x_p0-t.ref_mesh_x)[k]); oy=np.median((t.y_p0-t.ref_mesh_y)[t.y_ok]); s=dict(map=ev(EL.bench(f)),ns=32)
    for p in 'xy':
        q=pd.DataFrame(dict(acq_tag=z[f'{p}_tag'],event_id=z[f'{p}_eid'].astype(int),i=np.arange(len(z[f'{p}_eid'])),nsig=z[f'{p}_nsig'],ncl=z[f'{p}_ncl'],sat=z[f'{p}_sat']))
        m=t[t[f'{p}_ok']&t[f'{p}_quality_ok'].astype(bool)&(t[f'{p}_n_candidates']==1)&((t.x_p0>200) if (arm=='D' and p=='x') else True)].merge(q,on=['acq_tag','event_id']); m=m[~m.sat.astype(bool)&(m.nsig>=5)&(m.ncl==1)&(m[f'tan_ref_{p}'].abs()<.5)]
        s[p]=dict(j=m[f'tan_ref_{p}'].to_numpy(),w=m[f'{p}_tan_theta'].to_numpy()*b['v_drift']*b['kw'][p],u=199.29-(m.ref_mesh_x+ox).to_numpy(),v=(m.ref_mesh_y+oy).to_numpy()-199.29,S=z[f'{p}_S'][m.i.to_numpy()].astype(float),vt=np.ones(len(m)))
    if min(len(s[p]['j']) for p in 'xy')<80 or np.isnan(s['x']['w']).all(): print('skip',f); continue
    SETS[f.parts[-3].replace('resist_det6_','')[:12]]=s
for n,s in SETS.items():
    for p in 'xy': s[p]['rc'],s[p]['rr']=ratio(p,s[p]['j'],n); s[p]['pk']=np.median(s[p]['S'].max(1))
def one(boot,deg,P=P0,verbose=False):
    out={}
    for n,s in SETS.items():
        X,Y,u,v=s['map']; i=rng.integers(0,len(u),len(u)) if boot else rng.permutation(len(u)); T,N=cells(X,Y,u,v,Gf[s['ns']],i,60 if n=='n_TOF' else 20); sc=[];gg=[]
        for p in 'xy':
            q=s[p]; I=rng.integers(0,len(q['j']),len(q['j'])) if boot else np.arange(len(q['j'])); dg=min(deg,2) if (len(I)<250) else deg
            k=slope(q['j'][I],q['w'][I],q['u'][I],q['v'][I],dg)/np.mean(1/q['vt'][I]); S=q['S'][I]; Tb=Gf[s['ns']].fit(med(S))[1]; g=k*Tb/1e3/rat(q['rc'],Tb,q['pk']); gg.append(g); sc.append(g/anchor(T,q['u'][I],q['v'][I],P))
        out[n]=(np.array(gg),np.mean(sc)*T**P,N)
    return out
cen={}
for deg in (0,1,2,3):
    o=one(False,deg); cen[deg]=o; print(arm,'deg',deg,' | '.join('%s %.2f/%.2f'%(n,*v[0]) for n,v in o.items()),flush=True)
print(arm,'box ratio',{n:[round(float(rat(s[p]['rc'],Gf[s['ns']].fit(med(s[p]['S']))[1],s[p]['pk'])),3) for p in 'xy'] for n,s in SETS.items()},'sim rms',[round(SETS['n_TOF'][p]['rr'],4) for p in 'xy'],'n',{n:[len(s[p]['j']) for p in 'xy'] for n,s in SETS.items()})
NB={n:np.maximum(v[2],1) for n,v in cen[2].items()}
def diff(o):
    gn=o['n_TOF'][1]; num=den=0
    for n,v in o.items():
        if n!='n_TOF': w=np.where(np.isfinite(v[1]),NB[n],0); num=num+np.nan_to_num(v[1])*w; den=den+w
    gb=np.where(den>0,num/np.maximum(den,1),np.nan); D=gn-gb; k=np.isfinite(D); L=np.broadcast_to(np.arange(8)[None,:]<4,D.shape)
    pl=np.mean(o['n_TOF'][0])-np.mean([np.mean(v[0]) for n,v in o.items() if n!='n_TOF'])
    return np.array([D[k].mean(),D[k&L].mean(),D[k&~L].mean(),gn[k].mean(),gb[k].mean(),gn[k&L].mean(),gb[k&L].mean(),gn[k&~L].mean(),gb[k&~L].mean(),pl]),k.sum(),(k&L).sum()
lab=['all','x<0','x>0','nTOF','bench','nTOF x<0','bench x<0','nTOF x>0','bench x>0','plain']
BT=np.array([diff(one(True,2))[0] for _ in range(30)]); e=BT.std(0)
for deg in (0,1,2,3):
    r,n,nl=diff(cen[deg]); print(arm,f'deg {deg} cells {n} (x<0 {nl})',' '.join('%s %.2f+-%.2f'%(l,a,b) for l,a,b in zip(lab,r,e)),flush=True)
for P in (.5,.7): r,_,_=diff(one(False,2,P)); print(arm,'exponent',P,' '.join('%s %.2f'%(l,a) for l,a in zip(lab[:3],r)))
