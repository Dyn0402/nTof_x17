"""Q2 simulation: track direction in the chamber against the line from the source.  12B decays, all four arms.  Residual r = tan - (a + b pos), a,b fitted robustly (as in data)."""
import pandas as pd,numpy as np
G=dict(A=0)
def load(fn='g4_b12_gap.parquet'):
    d=pd.read_parquet(fn); n=np.where(d.arm.isin([2,3]),'z','x'); z=n=='z'
    P=d[['gx0','gy0','gz0']].to_numpy(); K=d[['px0','py0','pz0']].to_numpy(); sg=np.sign(np.where(z,P[:,2],P[:,0]))
    pn=np.where(z,K[:,2],K[:,0]); ph=np.where(z,K[:,0],K[:,2]); h=np.where(z,P[:,0],P[:,2]); D=abs(np.where(z,P[:,2],P[:,0]))
    d['th']=ph/pn*sg; d['tv']=K[:,1]/pn*sg; d['h']=h; d['v']=P[:,1]; d['D']=D; d['out']=pn*sg>0
    return d[d.out&(d.th.abs()<.6)&(d.tv.abs()<.6)]
def rob(pos,t,it=15):
    A=np.c_[np.ones_like(pos),pos]; w=np.ones(len(t))
    for _ in range(it):
        k=np.linalg.lstsq(A*w[:,None],t*w,rcond=None)[0]; r=t-A@k; s=1.4826*np.median(abs(r)); w=1/(1+(r/(1.5*s))**2)
    return k,r
def auc(a,b): 
    x=np.r_[a,b]; o=np.argsort(np.argsort(x)); return (o[len(a):].sum()-len(b)*(len(b)-1)/2)/(len(a)*len(b))
if __name__=='__main__':
    d=load(); d=d[(d.op=='Radioactivation')]; R=np.random.default_rng(1); print(len(d),'primary electrons in the gap'); d['rh']=0.;d['rv']=0.
    tr=(d.wall_bar_eV>.285e6)&(d.plas_bar_eV>3.2e6)
    for a,x in d.groupby('arm'):
        s=x[tr.loc[x.index]] if False else x[x.ke0>4]
        for c,p in (('h','th'),('v','tv')):
            k,_=rob(s[c].to_numpy(),s[p].to_numpy()); d.loc[d.arm==a,'r'+c]=x[p]-(k[0]+k[1]*x[c]); print('arm',a,c,'b*D',round(k[1]*x.D.median(),3))
    sm=.030  # rad, chamber angle resolution per view
    d['mh']=d.rh+R.normal(0,sm,len(d)); d['mv']=d.rv+R.normal(0,sm,len(d)); d['R0']=np.hypot(d.rh,d.rv); d['R']=np.hypot(d.mh,d.mv); s68=lambda x:(np.quantile(x,.84)-np.quantile(x,.16))/2
    L=[]
    for lo,hi in ((.5,1),(1,1.5),(1.5,2.5),(2.5,3.5),(3.5,4.5),(4.5,6),(6,8),(8,10),(10,13)):
        x=d[d.ke0.between(lo,hi)]; L.append(dict(ke=x.ke0.median(),n=len(x),s68_h=s68(x.rh),s68_v=s68(x.rv),s68_h_meas=s68(x.mh),s68_v_meas=s68(x.mv),medR=x.R.median(),f_trig=((x.wall_bar_eV>.285e6)&(x.plas_bar_eV>3.2e6)).mean()))
    T=pd.DataFrame(L); print(T.round(4).to_string()); T.to_csv('lever_sim.csv',index=False)
    g=lambda k:d[d.ke0.between(k*.9,k*1.1)].R.to_numpy()[:40000]
    for a,b in ((1,2),(1,5),(2,5),(4.5,8),(5,10)): print('AUC',a,'vs',b,round(auc(g(b),g(a)),3))
    t=d[tr]; print('triggered',len(t))
    q=pd.cut(t.plas_bar_eV/1e6,[3.2,3.6,4,4.5,5,6,8]); print(t.groupby(q,observed=True).agg(n=('ke0','size'),ke=('ke0','median'),R=('R','median'),sh=('mh',s68),sv=('mv',s68)).round(4))
    # within triggered: does R add energy information beyond plastic?
    x=t.sample(min(200000,len(t)),random_state=1); print('spearman ke-R',x.ke0.corr(x.R,method='spearman').round(3),'ke-plas',x.ke0.corr(x.plas_bar_eV,method='spearman').round(3))
