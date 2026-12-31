import warnings; warnings.filterwarnings('ignore')
import numpy as np,pandas as pd
W='/media/ucla/work/ntof_pass2/'; H8=W+'holistic8/'
def r68(x): x=np.asarray(x,float); x=x[np.isfinite(x)]; return (np.quantile(x,.84)-np.quantile(x,.16))/2 if len(x)>5 else np.nan
D0={'A':249.1,'C':230.1,'D':253.9}   # strip plane to the capsule axis (x -14.8, z -9.5)
def el(a,cols=(),late=25e6):
    c=list(dict.fromkeys(['run','subrun','event_id','x_local','y_local','tanx','tany','tanx_nomap','t_since_flash_ns','plastic_mv_this_arm','pred_plastic']+list(cols)))
    d=pd.read_parquet('el.parquet',columns=c,filters=[('arm','==',a)]); d=d[d.t_since_flash_ns>late].copy(); d['u']=d.x_local-D0[a]*d.tanx; d['v']=d.y_local-D0[a]*d.tany; d['un']=d.x_local-D0[a]*d.tanx_nomap; d['blk']=(d.run.astype(str).str[4:].astype(int)//4)%2; return d
def digi(sel=True):
    """digitised 12B electrons of refpoint (lone, > 4 MeV and all kinds kept as flag); u0r = reconstructed crossing of the capsule plane, ut = true"""
    O=[]
    for A in 'AC':
        d=pd.read_parquet(W+f'g4lib2/b12_digi/b12_{A}.parquet',columns=['x_ok','y_ok','x_quality_ok','y_quality_ok','x_p0','x_tan_theta','y_p0','y_tan_theta','x_tan_err','x_isochronous','x_n_strips','x_n_flagged_strips','x_q_sum','tan_u','tan_v','u_mesh','v_mesh','w_lo','w_hi','dom_share','dom_ke_gap','file','eventID','n_tracks','x_n_candidates'])
        d=d[(d.x_ok==True)&(d.x_quality_ok==True)&(d.w_hi-d.w_lo>20)&(d.dom_share>.8)&(d.tan_u.abs()<.7)&(d.tan_v.abs()<.7)].copy(); up=d.x_p0-199.29; g=(d.x_tan_theta.abs()<.5)&(d.tan_u.abs()<.5)
        st=np.sign(np.corrcoef(d.x_tan_theta[g],d.tan_u[g])[0,1]); sp=np.sign(np.corrcoef(up[g],d.u_mesh[g])[0,1]); d['x_local']=sp*up; d['tanx']=st*d.x_tan_theta; d['tt']=d.tan_u; d['arm']=A
        d['u']=d.x_local-239.6*d.tanx; d['ut']=d.u_mesh-239.6*d.tan_u; O.append(d)
    return pd.concat(O,ignore_index=True)
def mup():
    """beam-off muons, one gated A and one gated C track; reference = line of the two mid-gap points"""
    d=pd.read_parquet('mu.parquet'); d=d[d.gated.fillna(False).astype(bool)&(d.nev==1)].copy(); ZM=239.6-14.5; d['sx']=d.d_x/d.d_z; d['sy']=d.d_y/d.d_z; z=np.where(d.arm=='A',ZM,-ZM); d['xm']=d.p0_x+d.sx*(z-d.p0_z); d['ym']=d.p0_y+d.sy*(z-d.p0_z)
    k=['run','subrun','event_id']
    for q in('run','subrun'): d[q]=d[q].astype(str)
    p=d[d.arm=='A'].merge(d[d.arm=='C'],on=k,suffixes=('A','C')); L=2*ZM; p['lx']=(p.xmA-p.xmC)/L; p['ly']=(p.ymA-p.ymC)/L
    for a in 'AC': p['rx'+a]=1e3*(p['sx'+a]-p.lx); p['ry'+a]=1e3*(p['sy'+a]-p.ly)
    return p
