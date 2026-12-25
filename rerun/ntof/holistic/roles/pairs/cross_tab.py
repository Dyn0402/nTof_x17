"""cross_tab.py -- one row per pair of selected tracks in two different chambers (A, C, D; B by position with the line drawn from the measured capsule), t >= 5 ms, beam and beam-off. -> cache/cross_{beam,cosmic}.parquet"""
from lib import *
CAP=np.array([-12.2,-35.,-5.7]); SL=np.array([-.082,1.,.097]); AX=SL/np.linalg.norm(SL)
def lines(P1,D1,P2,D2):
    w=P1-P2; b=(D1*D2).sum(1); d=(D1*w).sum(1); e=(D2*w).sum(1); den=np.maximum(1-b*b,1e-9); s=(b*e-d)/den; t=(e-b*d)/den; Q1=P1+s[:,None]*D1; Q2=P2+t[:,None]*D2; return np.linalg.norm(Q1-Q2,axis=1),(Q1+Q2)/2,b
def axis_miss(P,D):                                            # signed-less distance of a line to the capsule axis, and the height there
    n=np.cross(D,AX); nn=np.linalg.norm(n,axis=1); w=P-CAP; miss=abs((w*n).sum(1))/nn; b=(D*AX).sum(1); s=(b*(w@AX)-(w*D).sum(1))/(1-b*b); return miss,(P+s[:,None]*D)[:,1]
C=['p0_x','p0_y','p0_z','d_x','d_y','d_z','x_local','y_local','q_total','dca_source_mm','low_charge','d_hole','d_faint','b_box','track_id','bunch']+[f'{k}_{x}' for k in('coinc','wall','plastic') for x in 'ABCD']
if __name__=='__main__':
    for name,kw in (('beam',dict(lo=5)),('cosmic',dict(cosmic=True))):
        d=load(C,arms='ACD',**kw); d['t0']=(d.x_t0+d.y_t0)/2; d['n']=d.groupby(['ev','arm'],observed=True).ms.transform('size'); na=d.groupby('ev').arm.transform('nunique'); print(name,'events',d.ev.nunique(),'with 2+ chambers',d[na>=2].ev.nunique())
        T=d[['ev','arm','ms']].drop_duplicates(['ev','arm']); T.astype({'arm':str}).to_parquet(f'cache/ev_{name}.parquet')
        d=d[na>=2].copy(); d['arm']=d.arm.astype(str); P,D=d[['p0_x','p0_y','p0_z']].to_numpy(float),d[['d_x','d_y','d_z']].to_numpy(float); D/=np.linalg.norm(D,axis=1)[:,None]; D*=-np.sign((P*D).sum(1)-0)[:,None]*-1        # outwards
        d['miss'],d['h']=axis_miss(P,D); d[['d_x','d_y','d_z']]=D; out=[]
        for a,c in (('A','C'),('A','D'),('C','D')):
            j=d[d.arm==a].merge(d[d.arm==c].drop(columns=['ms','run','sub']+[f'{k}_{x}' for k in('coinc','wall','plastic') for x in 'ABCD']+['bunch']),on='ev',suffixes=('1','2')); g=lambda c0,s:j[[f'{c0}_{x}{s}' for x in 'xyz']].to_numpy(float)
            j['doca'],V,b=lines(g('p0',1),g('d',1),g('p0',2),g('d',2)); j['open']=np.degrees(np.arccos(np.clip(b,-1,1))); j[['vx','vy','vz']]=V; w=V-CAP; j['vax']=np.linalg.norm(w-(w@AX)[:,None]*AX,axis=1); j['pair']=a+c; out.append(j)
        J=pd.concat(out,ignore_index=True); J['dt']=J.t02-J.t01; J.drop(columns=['tag','subrun'],errors='ignore').to_parquet(f'cache/cross_{name}.parquet'); print(J.pair.value_counts().to_dict())
