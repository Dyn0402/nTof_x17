"""years.py -- SILI 6Li(n,t) counts per 7e12 recorded protons, 2021-2026, same cuts for all years.
Peaks (alpha, triton) are found per detector and run in 1.4-13.3 ms; an event counts if 0.75 alpha < amp < 1.25 triton. Fallback width check: the count between the peaks. -> years.csv, tof_years.npz"""
import numpy as np,pandas as pd,glob,re
from concurrent.futures import ProcessPoolExecutor
from ana import tE,L,c
W=dict(th=(.0105,.1),ep=(.1,1.),ev=(1.,100.),kev=(100.,1e4)); TW={k:(tE(b),tE(a)) for k,(a,b) in W.items()}
def one(f):
    r=int(re.search(r's_(\d+)',f)[1]); z=np.load(f); a=z['a'].astype(float); d=z['d']; PI0=z['P_PulseIntensity'].astype(float); u,ix=np.unique(z['P_BunchNumber'],return_index=True); PI=PI0[ix]; good=PI>1e12
    if good.sum()<100: return None
    b=z['b']; ok=np.isin(b,u[good]); a=a[ok];d=d[ok];T=z['t'][ok].astype(float); 
    yr=2000+int(np.median(z['P_date']))//10000%100
    pf=np.median(z['P_tof'][ix][good]); dt=11685.-DP.get('x',0)
    T=T-pf+DLY+L/c*1e9
    P=PI[good].sum()/7e12; D=dict(run=r,date=int(np.median(z['P_date'])),n=int(good.sum()),PI=PI[good].mean()/1e12,ded=(PI[good]>6e12).mean(),fsS=z['fs'][1],pf=pf,pk=np.median((z['P_area'][ix]/PI)[good])*1e12)
    tot={w:0 for w in W}; H=[]
    for k in range(1,5):
        x=a[(d==k)&(T>1.4e6)&(T<13.3e6)]
        if len(x)<500: return D|dict(bad=1)
        # log-amplitude histogram: two equal narrow peaks with ratio 1.40-1.50
        e=np.geomspace(700,50000,430); h=np.convolve(np.histogram(x,e)[0],np.ones(3)/3,'same'); m=np.sqrt(e[1:]*e[:-1]); s=int(round(np.log(1.44)/np.log(e[1]/e[0]))); g=np.array([np.sqrt(h[i]*max(h[i+s-3:i+s+4])) for i in range(len(h)-s-4)]); i=np.argmax(g); p1=m[i]; j=i+s-3+np.argmax(h[i+s-3:i+s+4]); p2=m[j]
        D[f'al{k}']=p1; D[f'tr{k}']=p2; q=(d==k)&(a>.75*p1)&(a<1.25*p2); D[f'fa{k}']=((a[q]<(p1+p2)/2)).mean()
        D[f'side{k}']=((d==k)&(a>1.25*p2)&(a<1.5*p2)&(T>1.4e6)&(T<13.3e6)).sum()/len(x)
        for w,(lo,hi) in TW.items(): v=(q&(T>lo)&(T<hi)).sum(); D[f'{w}{k}']=v/P; tot[w]+=v
        H.append(np.histogram(np.log10(T[q]),bins=np.arange(3.5,7.301,.02))[0]/P)
    for w,v in tot.items(): D[w]=v/P; D['e_'+w]=v**.5/P
    D['H']=sum(H); return D
DP={}; DLY=63.   # gamma flash after pick-up time; irrelevant above 10 us
if __name__=='__main__':
    with ProcessPoolExecutor(3) as ex: R=[x for x in ex.map(one,sorted(glob.glob('red21/s_??????.npz'))+sorted(glob.glob('red/s_??????.npz'))) if x]
    np.savez('tof_years.npz',**{str(x['run']):x.pop('H') for x in R if 'H' in x}); D=pd.DataFrame(R).sort_values('run'); D.to_csv('years.csv',index=False)
    print(D[['run','date','n','PI','ded','pf','pk','al1','tr1','fa1','fa3','side1','th','ep','ev','kev','e_ep']].iloc[::8].round(3).to_string())
