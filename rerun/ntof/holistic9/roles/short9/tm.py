"""tm.py -- Geant4 samples of sim/ in the bins of meas.npz, pulses per source particle; chi2 of one-component fits to short part and 28Al part"""
import numpy as np,uproot,glob,re,sys; from ntof_calorimetry import scint_cal as sc
M=np.load('meas.npz'); eW,eP,eY=M['eW'],M['eP'],M['eY']; A='DBAC'; rng=np.random.default_rng(3); SY=45.; NR=4
def tmpl(f):
    s=open(f.replace('_clu.root','.log')).read(); n=int(re.search(r'Run Summary.*events (\d+)',s).group(1)); a=uproot.open(f)['clu'].arrays(['arm','g','p','wy','t'],library='np'); hw=0;hb=0;hc=0;hy=0;hyl=0
    for r in range(NR):
        for i in range(4):
            m=a['arm']==i
            if not m.any(): continue
            pb=np.zeros((m.sum(),2))
            for b in(0,1): x=a['p'][m,b].astype(float); k=x>.1; pb[k,b]=sc.plastic_MeV(sc.smear_mV(x[k],A[i]+str(b+1),rng,period='prod'),A[i]+str(b+1),period='prod')[0]
            hb=hb+np.histogram(pb[pb>0],eP)[0]
            for g in range(4):
                x=a['g'][m,g].astype(float); k=x>.05; e=sc.smear_wall_mV(x[k],A[i]+str(g+1),rng)/sc.W.k[A[i]+str(g+1)]; hw=hw+np.histogram(e,eW)[0]; hc=hc+np.histogram(e[pb[k].max(1)>.5],eW)[0]
                y=a['wy'][m,g][k]+rng.normal(size=k.sum())*SY/np.sqrt(np.maximum(e,.3)); q=(e>=.4)&(e<2); h=np.histogram(y[q],eY)[0]; hy=hy+h; hyl=hyl+(h if A[i]!='A' else 0)
    h=np.r_[hw,hb,hc,hy,hyl]/NR; return h/n,np.sqrt(np.maximum(h,.3))/n,n
nW,nP,nY=len(eW)-1,len(eP)-1,len(eY)-1; SL=dict(w=slice(0,nW),b=slice(nW,nW+nP),c=slice(nW+nP,2*nW+nP),y=slice(2*nW+nP,2*nW+nP+nY))
def data(T='8',k=0): return np.concatenate([M[x+T][:,k] for x in 'wbcy']),np.concatenate([M[x+T][:,k+1] for x in 'wbcy'])
def load(): return {f[4:-9]:tmpl(f) for f in sorted([f for f in glob.glob('sim/*_clu.root') if 'fast' not in f]) if 'Run Summary' in open(f.replace('_clu.root','.log')).read()}
def fit1(y,e,h,he,parts='wb'):
    ix=np.concatenate([np.r_[SL[p]] for p in parts]); y,e,h,he=y[ix],e[ix],h[ix],he[ix]; n=(y*h/e**2).sum()/(h*h/e**2).sum()
    for _ in range(10): V=e**2+(n*he)**2; n=(y*h/V).sum()/(h*h/V).sum()
    return n,1/np.sqrt((h*h/V).sum())
def chi(y,e,h,he,n,p): s=SL[p]; return ((y[s]-n*h[s])**2/(e[s]**2+(n*he[s])**2)).sum()
def shape(y,e,h,he): s=SL['y']; n=y[s].sum()/h[s].sum(); return ((y[s]-n*h[s])**2/(e[s]**2+(n*he[s])**2)).sum()
if __name__=='__main__':
    T=load(); np.savez('tmpl.npz',**{k:np.array(v[:2]) for k,v in T.items()}); yc=(eY[1:]+eY[:-1])/2
    for lab,k in(('SHORT',0),('28Al',2)):
        y,e=data('8',k); s=SL['y']; print(lab,'data: walls .3-2 %.0f, bars .5-3 %.0f, bars 3-9 %.0f, up/down %.2f, |y|<80 %.2f'%(y[SL['w']][1:10].sum(),y[SL['b']][:6].sum(),y[SL['b']][6:].sum(),y[s][5:].sum()/y[s][:4].sum(),y[s][3:6].sum()/y[s].sum())); print(' sample      particles   err | chi2 walls(12) bars(8) wall&bar(12) height shape(8) | up/down |y|<80 | per 1000: walls .3-2, walls .5-1.2, bars .5-3, bars 1-3, bars 3-9')
        for q,(h,he,n) in T.items(): a,ea=fit1(y,e,h,he); H=h[s]; print(f' {q:9s} {a:10.0f} {ea:6.0f} | {chi(y,e,h,he,a,"w"):6.1f} {chi(y,e,h,he,a,"b"):6.1f} {chi(y,e,h,he,a,"c"):6.1f} {shape(y,e,h,he):6.1f} | {H[5:].sum()/H[:4].sum():5.2f} {H[3:6].sum()/H.sum():5.2f} |',*(f'{1000*h[SL[p]][i].sum():7.2f}' for p,i in(('w',slice(1,10)),('w',slice(3,7)),('b',slice(0,6)),('b',slice(2,6)),('b',slice(6,8)))))
