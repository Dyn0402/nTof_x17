"""b1.py -- bias map from the 12B band (even run blocks, relative to the simulation), refpoint's budget before and after, on odd blocks; muon test"""
from w import *
from scipy.ndimage import gaussian_filter
import json
rng=np.random.default_rng(5); X=[f[:-15] for f in sorted(glob.glob('../../holistic8/refpoint/sim/*_tracks.parquet'))]; t=sims(X)
P=pd.read_parquet('../../holistic8/pointing/sim.parquet'); P=P[(P.tur.abs()<.5)&(P.tvr.abs()<.5)]
L={'A':249.1,'C':230.1,'D':253.9}; BX,BY=5.,25.; ex=np.arange(-150,150.1,BX); ey=np.arange(-150,150.1,BY); eb=np.arange(3,9.1,1.)
def basis(x,y): x=np.clip(x,-145,145)/100; y=np.clip(y,-140,140)/100; return np.stack([x**i*y**j for i in range(8) for j in range(4) if i+2*j<=8],1)
def rob(x,y,u):
    B=basis(x,y); w=np.ones(len(u)); 
    for _ in range(25): c=np.linalg.lstsq(B*w[:,None],u*w,rcond=None)[0]; r=u-B@c; w=np.where(abs(r)<60,1/np.sqrt(np.maximum(abs(r),1.)),0)   # median regression
    return c
def amap(x,y,u,sm):
    """cell medians minus the smooth simulation curve; 5 x 25 mm, empty or poor cells from smoothing"""
    i=np.digitize(x,ex)-1; j=np.digitize(y,ey)-1; ok=(i>=0)&(i<len(ex)-1)&(j>=0)&(j<len(ey)-1)&(abs(u)<60); g=pd.DataFrame(dict(i=i[ok],j=j[ok],u=u[ok])).groupby(['i','j']).u.agg(['median','size']); M=np.zeros((len(ex)-1,len(ey)-1)); N=M.copy(); M[g.index.get_level_values(0),g.index.get_level_values(1)]=g['median']; N[g.index.get_level_values(0),g.index.get_level_values(1)]=g['size']; return M,N
def look(M,x,y): i=np.clip(np.digitize(x,ex)-1,0,len(ex)-2); j=np.clip(np.digitize(y,ey)-1,0,len(ey)-2); return M[i,j]
def main():
    out=[]; maps={}
    for a in 'ACD':
        d=data(a); d=d[(d.E>3)&(d.E<9)].copy(); d['blk']=(d.run.astype(str).str[4:].astype(int)//4)%2; q=model(t,a,'full',rng); q=q[(q.E>3)&(q.E<9)]
        # true crossing of the capsule plane, right lever: s*sqrt = x-D*tan -> tan
        D=239.6 if a!='D' else 239.1; q['tr']=(q.x-q.s*np.sqrt(1+q.tx**2))/D; q['u']=q.x-L[a]*q.tr; d['u']=d.x_local-L[a]*d.tanx; cd=np.median(cen(d.u.to_numpy())); d['u']=cen(d.u.to_numpy()); q['u']=cen(q.u.to_numpy())
        p=P[P.a==a]; pu=cen((p.xm-L[a]*p.tur).to_numpy()); sx,sy,su=np.r_[q.x,p.xm],np.r_[q.y,p.ym],np.r_[q.u,pu]; k=abs(su)<60; c=rob(sx[k],sy[k],su[k])
        S=basis((ex[:-1,None]+ex[1:,None])[:,:]/2*np.ones((1,len(ey)-1))if 0 else np.repeat((ex[:-1]+ex[1:])/2,len(ey)-1),np.tile((ey[:-1]+ey[1:])/2,len(ex)-1))@c; S=S.reshape(len(ex)-1,-1)
        B={}
        for b in(0,1,2):
            e=d if b==2 else d[d.blk==b]; M,N=amap(e.x_local.to_numpy(),e.y_local.to_numpy(),e.u.to_numpy(),0); W0=np.minimum(N,2000); df=np.where(N>0,M-S,0); K=N/(N+100.); B[b]=(df*K,N,M)      # shrink poor cells
        maps[a]={'ex':ex.tolist(),'ey':ey.tolist(),'d_mm':B[2][0].round(2).tolist(),'n':B[2][1].astype(int).tolist(),'lever':L[a]}
        for area in('all','yonly','clean'):
            dd=cut(d,a,area); qq=cut(q,a,area,True); o=dd[dd.blk==1]; w=(np.histogram(o.E,eb)[0]/np.maximum(np.histogram(qq.E,eb)[0],1))[np.clip(np.digitize(qq.E,eb)-1,0,5)]
            x,y=o.x_local.to_numpy(),o.y_local.to_numpy(); u=o.u.to_numpy(); uc=u-look(B[0][0],x,y); nn=np.histogram2d(x,y,[ex,ey])[0]; k=(B[0][1]>100)&(B[1][1]>100); f=(D/L[a])/np.sqrt(1+o.tanx.to_numpy()**2); so=o.s.to_numpy(); sq=qq.s.to_numpy();  cov=np.average((B[0][0]-np.average(B[0][0][k],weights=nn[k]))[k]*(B[1][0]-np.average(B[1][0][k],weights=nn[k]))[k],weights=nn[k])
            # placebo: subtract also the whole median structure (data) and sim's own, i.e. compare inside columns
            ud=u-look(B[0][2],x,y); us=qq.u.to_numpy()-basis(qq.x.to_numpy(),qq.y.to_numpy())@c
            r0=rest(cen(u),cen(qq.u.to_numpy()),w); r1=rest(cen(uc),cen(qq.u.to_numpy()),w); r2=rest(cen(ud),cen(us),w); sa=dd.s.to_numpy(); wa=(np.histogram(dd.E,eb)[0]/np.maximum(np.histogram(qq.E,eb)[0],1))[np.clip(np.digitize(qq.E,eb)-1,0,5)]; p0=rest(cen(sa),cen(sq),wa); p1=rest(cen(so),cen(sq),w); p2=rest(cen(so-f*look(B[0][0],x,y)),cen(sq),w); g=lambda v:gfit(cen(v)[:150000],90)[1]
            row=dict(arm=a,area=area,n=len(u),w68=r68(cen(u)[abs(cen(u))<60]),w68c=r68(cen(uc)[abs(cen(uc))<60]),core=g(u),corec=g(uc),sim=g(qq.u.to_numpy()),biasvar=cov,rest=r0[0],rest_corr=r1[0],rest_incol=r2[0],RP_all=p0[0],RP_odd=p1[0],RP_odd_corr=p2[0]); out.append(row); print(' '.join(f'{k} {v:.2f}' if isinstance(v,float) else f'{k} {v}' for k,v in row.items()),flush=True)
    pd.DataFrame(out).to_csv('b1.csv',index=False); json.dump(maps,open('maps.json','w'))
if __name__=='__main__': main()
