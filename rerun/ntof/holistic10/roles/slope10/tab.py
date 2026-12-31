"""own table of the second tracks: refpair9/mine.parquet (pairs, times, walls) + columns of stage3_r5. -> sec.parquet ; own geometry"""
import numpy as np,pandas as pd,glob,sys
sys.path.insert(0,'.'); CAP=np.array([-12.2,-35.,-5.7]); AX=np.array([-.082,1.,.097]); AX/=np.linalg.norm(AX); R9='../../holistic9/refpair9/'
def nl(a): a=np.asarray(a); n=np.where(np.isin(a,('A','C')),2,0); return n,2-n
def V(d,c,i): return d[[f'{c}_{x}{i}' for x in 'xyz']].to_numpy(float)
def slopes(P,D,a,wmid=15.):
    """lateral and height: hit at mid gap, measured slope, chord slope (from the capsule axis; height from the capsule), all per unit of outward normal"""
    n,l=nl(a); r=np.arange(len(P)); s=np.sign(P[r,n]); D=D*(s*np.sign(D[r,n]))[:,None]; t=D/np.abs(D[r,n])[:,None]; M=P-wmid*t; d=np.abs(M[r,n]-CAP[n]); 
    y=M[:,1]-CAP[1]; ax=CAP[l]+AX[l]*y; 
    return dict(ul=M[r,l],uh=M[:,1],tl=t[r,l],th=t[:,1],cl=(M[r,l]-CAP[l])/d,ch=y/d,dn=d)
def miss(P,D):  # signed distance of the line from the capsule axis, height at closest approach
    n=np.cross(D,AX); n/=np.linalg.norm(n,axis=1)[:,None]; a=P-CAP; b=D@AX; s=((a@AX)*b-(a*D).sum(1))/np.maximum(1-b*b,1e-6); return (a*n).sum(1),a[:,1]+s*D[:,1]
def lines(P1,D1,P2,D2):
    w=P1-P2;b=(D1*D2).sum(1);d=(D1*w).sum(1);e=(D2*w).sum(1);q=np.maximum(1-b*b,1e-9);s=(b*e-d)/q;t=(e-b*d)/q;A=P1+s[:,None]*D1;B=P2+t[:,None]*D2;C=(A+B)/2-CAP; return np.linalg.norm(A-B,axis=1),np.linalg.norm(C-(C@AX)[:,None]*AX,axis=1),C[:,1]
if __name__=='__main__':
    w=pd.read_parquet(R9+'mine.parquet').reset_index(drop=True); print(len(w))
    for i in '12':
        P,D=V(w,'p0',i),V(w,'d',i); 
        for k,v in slopes(P,D,w['arm'+i]).items(): w[k+i]=v
        w['c'+i],w['h'+i]=miss(P,D)
    w['doca'],w['vax'],w['vy']=lines(V(w,'p0','1'),V(w,'d','1'),V(w,'p0','2'),V(w,'d','2'))
    # grazing pairs, own: line of one track within 30 mm of the mid-gap place of the other and slope > 1.2 there
    def pas(P,D,P2,D2,a2): 
        n,l=nl(a2); r=np.arange(len(P)); M=P2-15*D2/np.abs(D2[r,n])[:,None]; q=M-P; return np.linalg.norm(q-(q*D).sum(1)[:,None]*D,axis=1),np.abs(D[r,l]/D[r,n])
    m2,s2=pas(V(w,'p0','1'),V(w,'d','1'),V(w,'p0','2'),V(w,'d','2'),w.arm2); m1,s1=pas(V(w,'p0','2'),V(w,'d','2'),V(w,'p0','1'),V(w,'d','1'),w.arm1); w['graz']=((m2<40)&(s2>1.2))|((m1<40)&(s1>1.2))
    ex=['x_t0','y_t0','x_ftst','y_ftst','x_tan_err','y_tan_err','x_p0_err','y_p0_err','x_t0_err','y_t0_err','x_w','y_w','x_p0','y_p0','x_q_uend','y_q_uend','x_q_u50','y_q_u50','x_q_sum','y_q_sum','x_chi2','y_chi2','x_dof','y_dof','x_split_child','y_split_child','x_rescued','y_rescued','n_cand_x','n_cand_y','x_cens_frac','y_cens_frac','x_n_flagged','y_n_flagged','x_n_sig5','y_n_sig5','x_q_sig5','y_q_sig5','xy_time_ok','xy_balance_ok','t0_railed','censored_window','b_box','x_plausible','y_plausible','x_quality_ok','y_quality_ok','drift_t_end_ns','trig_this_arm','x_dchi2','y_dchi2','dtc_ns','tan_raw_x','tan_raw_y','v_t']
    O=[]
    for f,g in w.groupby('run'):
        import pyarrow.parquet as pq
        d=pd.read_parquet(f'../../stage3_r5/tracks_{f}.parquet',columns=['event_id','tag','arm','track_id']+ex,filters=[('event_id','in',g.event_id.unique().tolist())]); 
        for c in ex: d[c]=pd.to_numeric(d[c],errors='coerce').astype(float)
        d['ntr']=d.groupby(['event_id','tag','arm']).track_id.transform('size'); d['run']=f; O.append(d)
    d=pd.concat(O).drop_duplicates(['run','event_id','tag','arm','track_id'])
    for i in '12': w=w.merge(d.rename(columns={c:c+i for c in ex+['arm','track_id','ntr']}),on=['run','event_id','tag','arm'+i,'track_id'+i],how='left')
    w.to_parquet('sec.parquet'); print(len(w)); z=(w.doca<20)&(w.vy.abs()<45)&~w.graz
    print('rings own geometry (0-20,20-60,60-150,150-350)',[int((z&w.vax.between(a,b)).sum()) for a,b in ((0,20),(20,60),(60,150),(150,350))])
