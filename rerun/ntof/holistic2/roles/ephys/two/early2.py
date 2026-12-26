"""early2.py -- item 3, two chambers before 12 ms: signal region (doca < 20, vertex < 20 mm from the capsule axis, |vy| < 45 mm, walls in time within 8 ns), randoms = 150-600 ns late x 16/450 of the same slice, crossing electrons = side band (30-60 mm) x ratio measured in the same data at 26-76 ms. A-C also in the angle range 100-160 deg. -> early2.csv"""
import os,sys,numpy as np,pandas as pd; import lib as L
def get(p,S):
    os.chdir(p); L.TW=S[:3]; d=L.load(); os.chdir(H); d['w']=np.select([(d.ms>=a)&(d.ms<b) for a,b in S],range(len(S)),-1); return d[d.w>=0].drop_duplicates(['run','sub','pid','inn','off'])
H=os.getcwd(); SE=[(1.05,3),(3,5),(5,8),(8,12)]; SL=[(8,12),(12,26),(26,76)]; E=get(H,SE); O=get('/media/ucla/work/ntof_pass2/holistic2/redo/two',SL)
print('same pairs at 8-12 ms: mine',((E.w==3)&E.inn&E.sig&(E.pair=='AC')).sum(),'redo',((O.w==0)&O.inn&O.sig&(O.pair=='AC')).sum())
def cnt(d,m,k): q=d[m&d[k]]; n=q.inn.sum(); f=q.off.sum(); return n,f*16/450,np.sqrt(f)*16/450
RT={}
for nm,A in (('all',lambda d:d.open>0),('100-160',lambda d:(d.open>100)&(d.open<=160))):
    m=(O.pair=='AC')&(O.w==2); s=cnt(O,m&A(O),'sig'); b=cnt(O,m,'sb'); r=(s[0]-s[1])/(b[0]-b[1]); RT[nm]=(r,r*np.sqrt(1/s[0]+1/b[0])); print('A-C signal / side band at 26-76 ms',nm,RT[nm],s,b)
R=[]
for src,d,S in (('ephys',E,SE),('redo',O,SL[1:])):
    if src=='redo': d=d[d.w>=1].assign(w=d.w-1)
    for i,(lo,hi) in enumerate(S):
        for p in ('AC','AB+BC'):
            for nm,A in (('all',lambda d:d.open>0),('100-160',lambda d:(d.open>100)&(d.open<=160))):
                if p!='AC' and nm!='all': continue
                q=(d.w==i)&d.pair.isin(['AC'] if p=='AC' else ['AB','BC']); n,u,eu=cnt(d,q&A(d),'sig'); nb,ub,eub=cnt(d,q,'sb'); x=max(nb-ub,0)*RT[nm][0] if p=='AC' else 0; ex=np.hypot(np.sqrt(nb+eub**2)*RT[nm][0],max(nb-ub,0)*RT[nm][1]) if p=='AC' else 0; own=q&(d.trigY if 'trigY' in d else False)
                R.append(dict(src=src,lo=lo,hi=hi,pair=p,angle=nm,data=n,random=u,e_random=np.hypot(eu,.2*u),side_band=nb,side_random=ub,crossing=x,e_crossing=ex,expected=u+x,excess=n-u-x,e=np.sqrt(n+(.2*u)**2+eu**2+ex**2)))
R=pd.DataFrame(R); R['sigma']=R.excess/R.e.clip(lower=1); R.to_csv('../early2.csv',index=False); print(R.round(2).to_string())
q=E[E.inn&E.sig&(E.pair=='AC')]; print('halves (sub-run parity) 1-12 ms, A-C',q.groupby([q['sub'].str[-1:].astype(int)%2]).size().to_dict()); print(np.histogram(q.open,np.arange(90,181,10)))
