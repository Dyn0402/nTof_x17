"""step2.py -- measured position of the 2.223 MeV line (Compton step) in every run that has a pulse histogram: gain g relative to the table, from the SHAPE of the spectrum at 1.1-3 MeV only (no rate, no protons). Template: hydrogen gammas of Geant4 (escale's sim) smeared with the bar's width through the tube law, plus two exponentials. -> step2.csv"""
import sys,os,glob,numpy as np,pandas as pd; sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic2/escale'); import ll; from ll import nnls2,smear,BARS; import resp as RP
rng=np.random.default_rng(5); hy=np.maximum(ll.light(np.concatenate([ll.bars(ll.sim(q)[0],emin=.3) for q in('h_plas','h_liq','h_board','h_near')])),1e-3); hy=rng.choice(hy,150000,replace=False); Z=rng.normal(size=len(hy)); GG=np.linspace(.86,1.16,31)
def fit(AE,y,b,per,lo=1.1,hi=3.):
    t=smear(hy,Z,*RP.ab(b)); best=[]
    for g in GG:
        u,v=np.searchsorted(AE,[RP.mV(lo,b,per,dk=g),RP.mV(hi,b,per,dk=g)]); s=max((v-u)//14,1); v=u+(v-u)//s*s; ed=AE[u:v+1:s]; d=np.add.reduceat(y[u:v],np.arange(0,v-u,s)); e=RP.light(np.sqrt(ed[1:]*ed[:-1]),b,per,dk=g); de=np.diff(RP.light(ed,b,per,dk=g)); X=[np.histogram(RP.mV(t,b,per,dk=g),ed)[0]]+[de*np.exp(-e/x) for x in(.7,3.)]; vX=(.02*d)**2+d+1; c,c2=nnls2(d,vX,X); best.append(c2/max(len(d)-4,1))
    c=np.array(best); j=c.argmin(); j=min(max(j,1),len(GG)-2); p=np.polyfit(GG[max(j-4,0):j+5],c[max(j-4,0):j+5],2); g=-p[1]/2/p[0] if p[0]>0 else GG[j]; sg=np.sqrt(max(c.min(),1)/(p[0]*(len(d)-4))) if p[0]>0 else np.nan; m=float(RP.mV(1.95,b,per,dk=g)); return g,sg,c.min(),m
def y_ok(h): return h[1].sum()<2e4
def per(r): return 'none' if r<224400 else 'pre' if r<=224467 else 'jul17' if r<=224492 else 'jul18' if r<=224505 else 'jul19' if r<=224513 else 'prod'
if __name__=='__main__':
    O=[]; H={}
    for f in glob.glob('../ref4c/c1a_hist_*.npz')+glob.glob('bord_hist_*.npz'):
        z=np.load(f)
        for k in z.files:
            if k!='AE': H[k]=(z['AE'],z[k].astype(float),'2-11 ms, sample')
    for f in glob.glob('/media/ucla/work/ntof_pass2/holistic3/ref3/room2/r_*.npz'):
        z=np.load(f); r=f[-10:-4]; i,j=np.searchsorted(z['TE'],[1.99,11.01])
        for b in BARS: H[f'{r}_{b}']=(z['AE'],z['H_'+b][i:j].sum(0).astype(float),'2-11 ms, full run')
    for k in sorted(H):
        r,b=int(k[:6]),k[7:]; 
        if 224355<=r<=224449 or 224468<=r<=224489 or r==224506 or y_ok(H[k]): continue
        AE,y,s=H[k]; g,e,c,m=fit(AE,y,b,per(r)); O.append(dict(run=r,period=per(r),bar=b,g=g,eg=e,chi=c,step_mV=m,n=y.sum(),src=s))
    O=pd.DataFrame(O); O.to_csv('step2.csv',index=False); pd.set_option('display.width',220); print(O.pivot(index=['period','run'],columns='bar',values='g').round(3).to_string()); print('chi2/ndf',O.groupby('bar').chi.median().round(1).to_dict(),'err',O.groupby('period').eg.median().round(4).to_dict())
