"""raw strip speed (centroid per sample) vs known tan: closure on simulations, vs the pass's strip speed and the true line slope on data."""
from bdlib import *; import glob,json,sys
def dhat(arm,T,t0=-15.):
    """mean arrival time (since t0) of the charge seen in sample k, flat column of length T, template of the bundle"""
    z=np.load(W/f'ntof_pass1/bundles/pf/{arm}_E2_beam/arrays.npz'); g,h=z['grid'],z['tmpl_x']; u=np.arange(0,T,5.); ts=np.arange(20)*60.
    H=np.interp(ts[:,None]-t0-u[None],g,h,left=0,right=0); return (H*u).sum(1)/np.where(H.sum(1)>0,H.sum(1),1),H.sum(1)
def speed(S,M,Dh,lo,hi):
    k=np.arange(20)*60.; w=(k>=lo)&(k<=hi); S,M=S[:,w],M[:,w]; c=M/np.where(S>0,S,np.nan); ww=np.where(S>0,S,0)**2
    bad=(S<=.25*S.max(1,keepdims=True)); ww[bad]=0; c=np.where(bad,0,c); D=Dh[w][None]
    sw=ww.sum(1); mc=(ww*c).sum(1)/sw; mD=(ww*D).sum(1)/sw; return ((ww*(c-mc[:,None])*(D-mD[:,None])).sum(1)/(ww*(D-mD[:,None])**2).sum(1))*1e3   # um/ns
def line(x,y):
    b,e,m,s=boot(np.c_[x,np.ones(len(x))],y,60); return b[0],e[0],s
WIN=[(180,660),(180,420),(420,660),(300,780)]
def sims():
    for f in sorted(glob.glob(str(HERE/'sim?_*[xy].npz'))+glob.glob(str(HERE/'test_*[xy].npz'))):
        z=np.load(f); arm=Path(f).stem[-2]; T=float(z['gap']/z['v']*1e3); Dh,_=dhat(arm,T); ok=(z['ncl']==1)&(z['nsig']>=5)&(z['smax']<3370)
        t=z['tan'][ok]; r=[Path(f).stem,ok.sum(),float(z['v'])]
        for lo,hi in WIN: s=speed(z['S'][ok],z['M'][ok],Dh,lo,hi); s*=np.sign(np.corrcoef(s,t)[0,1]); a=line(t,s); r.append('%.2f+-%.2f'%a[:2])
        R=pd.read_parquet(HERE/f'{Path(f).stem[:-1]}_reco.parquet'); p=f[-5]; q=R[R.get(f'{p}_ok',False).fillna(False).astype(bool)]; w=q[f'{p}_tan_theta'].to_numpy(float)*31.; tt=q['tu' if p=='x' else 'tv'].to_numpy(float); i=np.isfinite(w)
        w*=np.sign(np.corrcoef(w[i],tt[i])[0,1]); a=line(tt[i],w[i]); print(*r,'| reco speed %.2f+-%.2f'%a[:2],'n',i.sum(),flush=True)
def data(arm,runs='*'):
    kw=json.load(open(W/f'ntof_pass1/bundles/pf/{arm}_E2_cos/bundle.json')); vb,kw=kw['v_drift'],kw['kw']; T0={'A':705,'C':935,'D':850}[arm]; Dh,_=dhat(arm,T0)
    for p in 'xy':
        o=[]
        for f in sorted(glob.glob(str(HERE/f'raw_run_149_{runs}_{arm}{p}.npz'))):
            z=np.load(f); sub='_'.join(Path(f).stem.split('_')[3:6]); 
            for t in np.unique(z['tag']):
                m=z['tag']==t; g=W/f'ntof_pass1/vt_npz/run_149/{sub}/vt_run_149_{sub}_{t}_{arm}.npz'
                if not g.exists(): continue
                n=np.load(g); a=pd.DataFrame(dict(eid=z['eid'][m],i=np.flatnonzero(m))).merge(pd.DataFrame(dict(eid=n['eid'],tan=n[f'{p}_tan_pass'],x=199.29-n['x_cen'])),on='eid')
                a['S']=list(z['S'][a.i]); a['M']=list(z['M'][a.i]); a['ok']=(z['ncl'][a.i]==1)&(z['nsig'][a.i]>=5)&(z['smax'][a.i]<3370); a['sub']=sub; a['tag']=t; o.append(a)
        Q=pd.concat(o,ignore_index=True); Q=Q[Q.ok&(Q.tan.abs()<.55)].reset_index(drop=True); S,M=np.stack(Q.S),np.stack(Q.M); w=Q.tan.to_numpy()*vb*kw[p]; r=[arm,p,len(Q)]
        for c,lab in ((np.ones(len(Q),bool),'all'),(Q.x<0,'x<0'),(Q.x>0,'x>0')):
            c=np.asarray(c); rr=[]
            for lo,hi in WIN: s=speed(S[c],M[c],Dh,lo,hi); s*=np.sign(np.nansum(s*w[c])); k=np.isfinite(s); a=line(w[c][k],s[k]); rr.append('%.3f+-%.3f'%a[:2])
            print(arm,p,lab,c.sum(),'raw speed / pass speed',*rr,flush=True)
        Q.drop(columns=['S','M','i']).assign(raw=speed(S,M,Dh,180,660),pas=w).to_parquet(HERE/f'rawspeed_{arm}{p}.parquet')
if __name__=='__main__':
    print('windows',WIN); print(np.round(dhat('D',850)[0])); sims()
    for a in 'ACD': data(a)
