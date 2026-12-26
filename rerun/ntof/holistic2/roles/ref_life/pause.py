"""pause.py -- decay of the singles in the two longest beam pauses (runs 224608-613: 93 min to 6 h after the last beam run; 224678-687: 65 min to 10 h) : rate against time, half-life free, spectrum, arms -> pause.csv"""
import numpy as np; from scipy.optimize import least_squares
L='../lifetime/sing/'; EP=np.array([.6,.8,1.,1.3,1.6,2.,2.5,3.,3.5,4.5,6.,8.,13.,30.]); EW=np.array([.11,.15,.2,.3,.4,.5,.7,1.,1.5,3.])
SET={'29 July':((224608,224609,224610,224611,224612,224613),224606),'6 Aug':((224678,224679,224680,224681,224682,224683,224684,224685,224686,224687),224676)}
def load(nm):
    rs,last=SET[nm]; t0=float(np.load(f'{L}pulses_{last}.npz')['t'].max()); t=[];SP=[];SW=[];nt=[]
    for r in rs: z=np.load(f'{L}{r}.npz'); k=z['t']>1e6; t.append((z['t'][k]-t0)/60); SP.append(z['SP'][k]); SW.append(z['SW'][k]); nt.append(z['nt'][k])
    t=np.concatenate(t); SP=np.concatenate(SP); SW=np.concatenate(SW); nt=np.concatenate(nt); g=nt<=12; w=SW.sum((1,2)); m=np.median(w); g&=w<m+8*np.sqrt(m)+20; return t[g],SP[g],SW[g]
def bins(t,y,w=6.):
    b=(t//w).astype(int); u,i=np.unique(b,return_inverse=True); n=np.bincount(i); s=np.bincount(i,y); k=n>100; return (np.bincount(i,t)/n)[k],s[k]/n[k]/.08,np.sqrt(s[k])/n[k]/.08
def fit(t,r,e,halfs,free=False):
    def mod(h): return np.c_[np.ones(len(t)),*[2**(-t/x) for x in h]]
    def lin(h): A=mod(h)/e[:,None]; C=np.linalg.pinv(A.T@A); p=C@A.T@(r/e); return p,np.sqrt(np.diag(C)),((r/e-A@p)**2).sum()
    if not free: return lin(halfs)
    g=np.geomspace(8,400,120); c=np.array([lin([x]+list(halfs))[2] for x in g]); i=c.argmin(); k=c<c[i]+max(1,c[i]/(len(t)-3)); return g[i],g[k][0],g[k][-1],c[i],lin([g[i]]+list(halfs))
if __name__=='__main__':
    T={'28Al':2.245,'27Mg':9.44,'128I':25.0,'38Cl':37.2,'116mIn':54.3,'56Mn':154.7,'24Na':898.,'41Ar':109.6,'64Cu':762.,'65Ni':151.,'66Cu':5.12,'41Ar+':109.6}
    for nm in SET:
        t,SP,SW=load(nm); print('==',nm,'windows',len(t),'minutes after last recorded pulse %.0f-%.0f'%(t.min(),t.max()))
        for lab,y in (('walls 0.11-3',SW.sum((1,2))),('walls 0.11-0.3',SW[:,:,:3].sum((1,2))),('walls 0.3-0.7',SW[:,:,3:6].sum((1,2))),('walls 0.7-1.5',SW[:,:,6:8].sum((1,2))),('walls 1.5-3',SW[:,:,8].sum(1)),('plastic 0.6-1',SP[:,:,:2].sum((1,2))),('plastic 1-1.6',SP[:,:,2:4].sum((1,2))),('plastic 1.6-2.5',SP[:,:,4:6].sum((1,2))),('plastic 2.5-4.5',SP[:,:,6:9].sum((1,2)))):
            a,r,e=bins(t,y.astype(float)); h,lo,hi,c,l=fit(a,r,e,[],True); print(f'{lab:16s} first {r[0]:.1f}+-{e[0]:.1f} last {r[-3:].mean():.1f} Hz; one free half-life {h:.0f} ({lo:.0f}-{hi:.0f}) min chi2 {c:.0f}/{len(a)-3} amp@t=0 {l[0][1]:.1f}+-{l[1][1]:.1f}; flat chi2 {fit(a,r,e,[])[2]:.0f}/{len(a)-1} |',' '.join(f'{k} {fit(a,r,e,[T[k]])[2]:.0f}' for k in('27Mg','38Cl','116mIn','41Ar','56Mn','24Na')))
        y=SW.sum((1,2)).astype(float); a,r,e=bins(t,y); print(np.c_[a,r,e][::3].round(1).tolist())
        for A in range(4): 
            a,r,e=bins(t,SW[:,A].sum(1).astype(float)); h,lo,hi,c,l=fit(a,r,e,[],True); a2,r2,e2=bins(t,SP[:,A].sum(1).astype(float)); h2,lo2,hi2,c2,l2=fit(a2,r2,e2,[],True); print('arm','ABCD'[A],f'walls {h:.0f} ({lo:.0f}-{hi:.0f}) min amp {l[0][1]:.1f}+-{l[1][1]:.1f} chi2 {c:.0f}/{len(a)-3}; plastics {h2:.0f} ({lo2:.0f}-{hi2:.0f}) amp {l2[0][1]:.1f}+-{l2[1][1]:.1f} chi2 {c2:.0f}')
