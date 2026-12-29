"""cnt.py -- own geometry, own counts per class and slice, own crossing prediction from the weighted sample (cache/sim.parquet columns gx.. px.. only), alternative side bands, jackknife by run. -> cnt.pkl, cnt.csv"""
import numpy as np,pandas as pd,sys,pickle
H4='/media/ucla/work/ntof_pass2/holistic4/pairs2/'; CR='/media/ucla/work/ntof_pass2/holistic5/cross/'
C0=np.array([-12.2,-35.,-5.7]); AX=np.array([-.082,1.,.097]); AX/=np.linalg.norm(AX); LIVE=pd.read_csv(H4+'live2.csv').live_s.to_numpy(); BOFF=52.9*3600
def geom(p1,t1,p2,t2):
    """lines x = p + (z - pz) t in A (z > 0) and C (z < 0). midpoint of the common perpendicular; opening angle of the outward directions"""
    a=np.c_[t1,np.ones(len(t1))]; b=np.c_[t2,np.ones(len(t2))]; n=np.cross(a,b); nn=(n**2).sum(1); w=p2-p1
    s=(np.cross(w,b)*n).sum(1)/nn; u=(np.cross(w,a)*n).sum(1)/nn; q1=p1+s[:,None]*a; q2=p2+u[:,None]*b; v=(q1+q2)/2-C0; doca=np.linalg.norm(q1-q2,axis=1)
    ca=(a*b).sum(1)/np.linalg.norm(a,axis=1)/np.linalg.norm(b,axis=1); o=np.degrees(np.arccos(np.clip(ca*np.sign(p1[:,2]*p2[:,2]),-1,1))); r=np.linalg.norm(np.cross(v,AX),axis=1); return pd.DataFrame(dict(doca=doca,open=o,r=r,vy=v[:,1]))
def cells(g):
    n=g.doca<20; f=(g.doca>=20)&(g.doca<40); l=g.vy.abs()<45; h=(g.vy.abs()>=45)&(g.vy.abs()<90); R=(g.open>129.1)&(g.open<=164.5); A=g.open>164.5; I=g.r<20; O=(g.r>=20)&(g.r<60)
    d={}
    for nm,b in (('std',n&l),('height',n&h),('doca',f&l)):
        for an,k in (('reg',R),('abv',A)):
            for rg,m in (('in',I),('out',O)): d[f'{nm}_{an}_{rg}']=b&k&m
    s=n&l; d['std_low_in']=s&I&(g.open>100)&(g.open<=129.1); d['sb']=s&g.r.between(30,60)&(g.open>150); d['tail']=s&g.r.between(30,60)&(g.open>100)&(g.open<=150); d['far']=s&(g.r>=60)&(g.r<200)&(g.open>129.1); d['sball']=s&g.r.between(20,60)&(g.open>129.1); d['abv_ex']=s&(g.r>=20)&(g.r<30)&(g.open>164.5); d['all20200']=s&(g.r>=20)&(g.r<200)&(g.open>129.1)
    return {k:v.to_numpy() for k,v in d.items()}
def data():
    d=pd.read_parquet(H4+'cache/pairs_beam.parquet'); d=d[d.pair=='AC'].copy(); s=np.where(d.arm1=='A',1.,-1.); tb=(d.y2-d.y1)-(-14.22)*s  # y1-y2 of (A-C) = 14.22
    ok=(d.t_arr_ns2-tb).abs()<2.5*np.sqrt(d.t_arr_err_ns2.fillna(60)**2+400); d['inn']=(tb.abs()<8)&ok; d['off']=tb.between(150,600)&ok; d['s']=pd.cut(d.ms,[8,12,26,76],labels=False,right=False); d=d[d.s.notna()]; T=lambda z,i:z[[f'd_x{i}',f'd_y{i}']].to_numpy(float)/z[[f'd_z{i}']].to_numpy(float); P=lambda z,i:z[[f'p0_{c}{i}' for c in 'xyz']].to_numpy(float)
    a=d[d.inn].drop_duplicates(['run','sub','pid']); b=d[d.off]; o=pd.read_parquet(H4+'cache/pairs_off.parquet'); o=o[o.pair=='AC']; G=[(z,cells(geom(P(z,1),T(z,1),P(z,2),T(z,2)))) for z in (a,b,o)]; N={}
    for k in G[0][1]: N[k]=(np.array([(G[0][1][k]&(a.s==t)).sum() for t in range(3)]),np.array([(G[1][1][k]&(b.s==t)).sum()*16/450 for t in range(3)]),G[2][1][k].sum()*LIVE/BOFF)
    return N
RES={a:np.load(H4+f'cache/cosres_{a}.npz') for a in 'AC'}
def smear(t,arm,r):
    out=t.copy()
    for l,c in ((2,'A'),(3,'C')):
        q=RES[c]; ts=np.abs(q['t']).max(1); i=np.argsort(ts); m=np.flatnonzero(arm==l); k=np.searchsorted(ts[i],np.abs(t[m]).max(1))+r.integers(-150,151,len(m)); out[m]+=q['r'][i[np.clip(k,0,len(i)-1)]]      # muons nearest in |tan|
    return out
def sim(S,r):
    p=[S[[f'g{c}{i}' for c in 'xyz']].to_numpy(float) for i in '12']; t=[S[[f'p{c}{i}' for c in 'xy']].to_numpy(float)/S[[f'pz{i}']].to_numpy(float) for i in '12']; return cells(geom(p[0],smear(t[0],S.arm1.to_numpy(),r),p[1],smear(t[1],S.arm2.to_numpy(),r)))
if __name__=='__main__':
    N=data(); pickle.dump(N,open('cnt.pkl','wb')); print(pd.DataFrame({k:np.r_[v[0],v[0].sum(),v[1].sum(),v[2].sum()] for k,v in N.items()},index=['8-12','12-26','26-76','all','unrel','cos']).T.round(1).to_string())
    a=np.load(H4+'cache/cosres_A.npz'); print(len(a['r']),np.quantile(np.abs(a['r']),.68,axis=0))
    q=pd.read_csv(CR+'pred_open.csv'); q=q[q['var'].str.startswith('main')]; print(q.pivot_table(index='cls',columns='win',values=['data','cross','e_sim','other','exp'],sort=False).round(1).to_string())
