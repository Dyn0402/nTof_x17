from mcdata import *
import importlib.util
TH=dict(A=25/85.,B=25/122.,C=25/120.,D=25/125.)
def datawall(rs):
    N=np.zeros(4);Q=0
    for r in rs:
        f=D+f'../yields/coinc/pairs_{r}.npz'
        if not os.path.exists(f): continue
        z=np.load(f); q=dict(zip(z['ix_BunchNumber'],z['ix_PulseIntensity'])); T=z['TB']/1e6; k=(T[:-1]>=.99)&(T[1:]<=20.01); N+=z['HW'][:,k].sum(1); Q+=sum(q.get(b,0) for b in z['bunches'])/7e12
    return N/Q,Q
if __name__=='__main__':
    for c in('3He','3He prod','B4C','none'): print(c,datawall(G[c] if c!='3He prod' else [224570,224640,224700]))
    AR='DBAC'
    for k in('s3he','snone','sb4c'):
        d=MC[k]; q=d[(d.t>1.008)&(d.t<20.32)]; r={}
        for a in range(4): x=q[q.arm==a]; r[AR[a]]=round(sum((x[f'g{g}']>TH[AR[a]]).sum() for g in range(4))*d.w[0],1)
        print(k,r)
