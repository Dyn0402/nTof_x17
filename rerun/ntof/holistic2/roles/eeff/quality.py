"""quality.py -- quality of tracks of A and C against time, dedicated / parasitic, runs >= 84.  Tracks: gated, own trigger, wall group matched, arrival time in the IN window; random tracks (late window) enter with negative weight.
slope_x : tan x against x at the strips, robust line (|residual| < 0.12), times 239.6 mm: 1 = straight lines from one point; a wrong drift velocity changes it by the same relative amount.
sig_x, sig_y: 68 % half width of tan about the capsule line (line of the late tracks, same for all slices), bias_x/y the median.  miss: |s| < 100 mm window.
ref_* : late tracks (30-76 ms) of the same class, weighted to the same distribution of charge (q_rel, 8 bins), |tan| (3 bins) of the slice."""
from lib import *; import cr3
RR=cr3.ratio(); E=np.r_[1:13,14,16,18,20,25,30.].astype(float); O=[]
def wq(v,w,q):
    o=np.argsort(v); c=np.cumsum(w[o]); return np.interp(np.array(q)*c[-1],np.maximum.accumulate(c),v[o])
def stat(g,w,L):
    r=dict(); rx=(g.tanx-L[0]-L[1]*g.p0_x).to_numpy(); ry=(g.tany-L[2]-L[3]*g.p0_y).to_numpy(); m=(abs(rx)<.35)&(abs(ry)<.6)
    for n,v in (('x',rx),('y',ry)): a,b,c=wq(v[m],w[m],[.16,.5,.84]); r['bias_'+n]=b; r['sig_'+n]=(c-a)/2
    x,t=g.p0_x.to_numpy(float),g.tanx.to_numpy(float); a,b=L[0],L[1]
    for _ in range(6): k=(abs(t-a-b*x)<.12); W=w[k]; mx=(W*x[k]).sum()/W.sum(); mt=(W*t[k]).sum()/W.sum(); b=(W*(x[k]-mx)*(t[k]-mt)).sum()/(W*(x[k]-mx)**2).sum(); a=mt-b*mx
    r['slope_x']=b/L[1]; r['e_slope']=np.sqrt((W*(t[k]-a-b*x[k])**2).sum()/W.sum()/max(W.sum(),1))/np.sqrt((W*(x[k]-mx)**2).sum()/W.sum())/abs(L[1])
    f=lambda c,q:wq(g[c].to_numpy(float),w,[q])[0]
    r.update(chi2x=f('x_chi2_ex',.5),chi2y=f('y_chi2_ex',.5),q=f('q_rel',.5),uendx=f('x_q_uend',.5),u90x=f('x_q_u90',.5),u50x=f('x_q_u50',.5),t0x=f('x_t0',.5),nx=f('x_n_strips',.5),ny=f('y_n_strips',.5)); a,b,c=wq(g.t_arr_ns.to_numpy(float),w,[.16,.5,.84]); r['tarr']=b; r['tarr_s']=(c-a)/2; r['cens']=(w*((g.x_cens_frac>0)|(g.y_cens_frac>0))).sum()/w.sum(); return r
if __name__=='__main__':
    for a in 'AC':
        q=pd.read_parquet(f'cache/q_{a}.parquet'); q=q[q.own&q.ok&~q.point_like&(q.in_|q['lt'])&q.q_rel.notna()]; q['w']=np.where(q.in_,1.,-RR[a][0]); 
        for half in ('all','even','odd'):
            Q=q if half=='all' else q[(q.si%2==1)==(half=='odd')]; late=Q[(Q.ms>30)&(Q.s.abs()<40)&Q.in_]; b1,b0=np.polyfit(late.p0_x,late.tanx,1)
            for _ in range(5): k=(late.tanx-b0-b1*late.p0_x).abs()<.12; b1,b0=np.polyfit(late.p0_x[k],late.tanx[k],1)
            c1,c0=np.polyfit(late.p0_y,late.tany,1); k=(late.tany-c0-c1*late.p0_y).abs()<.25; c1,c0=np.polyfit(late.p0_y[k],late.tany[k],1); L=(b0,b1,c0,c1); qb=np.quantile(late.q_rel,np.linspace(0,1,9)[1:-1]); cell=lambda g:np.digitize(g.q_rel,qb)*3+np.digitize(np.hypot(g.tanx,g.tany),[.15,.3])
            for c in (0,1):
                R=Q[(Q.ded==bool(c))&(Q.ms>30)].iloc[::4]; cr=cell(R); nr=np.bincount(cr,R.w,minlength=24)
                for lo,hi in zip(E[:-1],E[1:]):
                    g=Q[(Q.ded==bool(c))&(Q.ms>=lo)&(Q.ms<hi)]
                    if g.w.sum()<150: continue
                    r=stat(g,g.w.to_numpy(),L); ng=np.bincount(cell(g),g.w,minlength=24); wr=R.w.to_numpy()*np.where(nr>0,np.maximum(ng,0)/np.maximum(nr,1),0)[cr]; rr=stat(R,wr,L); O.append(dict(half=half,arm=a,ded=c,lo=lo,hi=hi,n=g.w.sum(),**r,**{'ref_'+k:v for k,v in rr.items()}))
    O=pd.DataFrame(O); O.to_csv('quality.csv',index=False); P=O[O.half=='all']
    for grp in (['n','bias_x','ref_bias_x','sig_x','ref_sig_x','bias_y','ref_bias_y','sig_y','ref_sig_y','slope_x','e_slope','ref_slope_x'],['chi2x','ref_chi2x','chi2y','ref_chi2y','q','uendx','ref_uendx','u90x','ref_u90x','u50x','ref_u50x','t0x','ref_t0x','nx','ref_nx','ny','ref_ny','tarr','ref_tarr','tarr_s','ref_tarr_s','cens']): print(P[['arm','ded','lo']+grp].round(3).to_string())
