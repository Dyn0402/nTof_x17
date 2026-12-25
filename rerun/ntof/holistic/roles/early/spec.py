from lib import *; np.set_printoptions(linewidth=230,suppress=True,precision=1)
MV=dict(PSSA1=37.6,PSSA2=40.9,PSSB1=81.4,PSSB2=58.3,PSSC1=76.5,PSSC2=65.6,PSSD1=48.2,PSSD2=62.6)
EB=np.array([.3,.5,.75,1,1.25,1.5,1.75,2,2.25,2.5,3,3.5,4,5,6,7,8,10.])
def cum(h,A,e): return np.interp(np.log(e),np.log(A),np.r_[0,np.cumsum(h)])
if __name__=='__main__':
    import csv
    P,H,Q,TE,AE=load(G['3He prod']); i,j=np.searchsorted(TE,[.99,19.9]); t0,t1=TE[i],TE[j]; print('window',t0,t1); T=0
    print('MeV   ',EB[:-1])
    for k,m in MV.items():
        h=H[k][:,i:j].sum((0,1))/Q.sum(); r=np.diff(cum(h,AE/m,EB)); T=T+r; print(k,r)
    print('sum 8 ',T)
    W=dict(s3he=3e6*3,snone=5e6,sb4c=3e6); ord_={}
    for s,n in W.items():
        fs=glob.glob(D+f'sim/{s}_*_nsingles.csv'); N=0; O=0; vols={}
        for f in fs:
            pr=[l for l in open(f.replace('_nsingles.csv','.log'),errors='ignore') if 'TIME' in l]
            L=[l.rstrip().split(',') for l in open(f)]; L=[l for l in L if len(l)==12]
            d=np.array([[float(x) for x in l[:9]] for l in L]); v=np.array([l[9] for l in L]); k=(d[:,8]>=t0)&(d[:,8]<t1); d=d[k]; v=v[k]
            for b in(5,6): O=O+np.histogram(d[:,b],EB)[0]
            for x in set(v): vols[x]=vols.get(x,0)+((np.maximum(d[:,5],d[:,6])>=3)&(v==x)).sum()
        w=5.33e6/n; print(s,'per pulse',O*w,'\n   err',O**.5*w,'\n ratio data/sim' if s=='s3he' else '',T/np.maximum(O*w,1e-9) if s=='s3he' else ''); print({a:round(b*w,1) for a,b in sorted(vols.items(),key=lambda z:-z[1])[:12]})
