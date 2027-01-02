"""x3.py -- can ANY change of the source (size, place, shape) give the pattern over the columns? The extra variance of a source seen at angle th is Vx cos2 + Vz sin2 + 2 Cxz sin cos (A, C; x and z exchanged for D), the same three numbers for all chambers. All relative signs of Cxz are tried, the best is quoted.
Then the same + one constant per chamber, + scattering. Left/right difference in A and C. Systematic floor on V: 0, 5 mm2. -> x3.csv"""
import numpy as np,pandas as pd,itertools; from scipy.stats import chi2 as X2; from beamw import dat
R=pd.read_csv('a4_cells.csv'); R=R[R.by=='x'].reset_index(drop=True); R['V']=(R.new+R.old)/2; R['e']=np.hypot(R[['e_new','e_old']].max(axis=1),(R.new-R.old)/2); D={a:dat(a) for a in 'ACD'}; R['t']=[D[r.arm].tx[D[r.arm].x.between(r.lo2,r.hi2)].median() for r in R.itertuples()]; th=np.arctan(R.t); c,s=np.cos(th),np.sin(th); isD=(R.arm=='D').to_numpy(); O=[]
def fit(X,fl): e=np.hypot(R.e,fl); M=X/e.to_numpy()[:,None]; y=(R.V/e).to_numpy(); p,*_=np.linalg.lstsq(M,y,rcond=None); return ((y-M@p)**2).sum(),p
for fl in(0,5):
    for nm in('any source','any source + constant per chamber','any source + scattering','constant per chamber','constant per chamber and side'):
        B=[]
        for sg in itertools.product((1,-1),repeat=2):
            q=np.where(R.arm=='A',1,np.where(R.arm=='C',sg[0],sg[1])); X=np.c_[np.where(isD,s**2,c**2),np.where(isD,c**2,s**2),2*s*c*q]; K=np.stack([(R.arm==a)*1. for a in 'ACD'],1)
            if nm=='constant per chamber': X=K
            elif 'side' in nm: X=np.concatenate([K*(R.t<0).to_numpy()[:,None],K*(R.t>0).to_numpy()[:,None]],1)
            elif 'constant' in nm: X=np.c_[X,K]
            elif 'scatt' in nm: X=np.c_[X,R.S]
            x2,p=fit(X,fl); B.append((x2,p,np.linalg.matrix_rank(X)))
        x2,p,k=min(B,key=lambda b:b[0]); O.append((nm,fl,x2,len(R)-k,X2.sf(x2,len(R)-k),np.round(p,1)))
O=pd.DataFrame(O,columns='cause floor chi2 ndf p par'.split()); O.to_csv('x3.csv',index=False); print(O.to_string())
for a in 'ACD':
    for nm,k in(('tan<0',R.t<0),('tan>0',R.t>0)): g=R[(R.arm==a)&k]; w=1/g.e**2; print(a,nm,'V %.1f +- %.1f'%((w*g.V).sum()/w.sum(),w.sum()**-.5),'tan',g.t.round(2).tolist(),'V',g.V.round(0).tolist())
R[['arm','lo2','hi2','t','V','e']].to_csv('cols.csv',index=False)
