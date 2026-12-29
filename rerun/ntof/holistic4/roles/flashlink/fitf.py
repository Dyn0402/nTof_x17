"""fitf.py -- common factor f on the field outside the beam, fitted to the early pulses in 3 times x (soft, hard) of each target, then asked for the flash and the dose. Errors: data 3 % (soft) and 8 % (hard) scale, Geant4 baseline 10 % scale (each common to the 3 times of one window), plus 5 % per time slice and Geant4 statistics. -> fitf.csv"""
import os,numpy as np,pandas as pd
W=os.path.dirname(os.path.abspath(__file__))+'/'; Rm='/media/ucla/work/ntof_pass2/holistic3/room/'; TW={'1-4':'_t1.0079-4','4-7':'_t4-7','7-20':'_t7-19.95'}
E=pd.read_csv(W+'edge_split.csv').groupby(['set','win','t']).agg(n=('n','sum'),e=('e',lambda x:(x**2).sum()**.5)); D={}
for w,tag in TW.items():
    d=pd.read_csv(Rm+f'base_data{tag}.csv').groupby('per')[['soft','hard']].sum(); g=pd.read_csv(Rm+f'base_mc{tag}.csv').groupby('set')[['soft','hard','v_soft','v_hard']].sum()
    for t in('none','B4C','3He'):
        for x in('soft','hard'): D[t,x,w]=(d.loc[t,x],g.loc[t,x],g.loc[t,'v_'+x]**.5)
def chi(ts,pb,f):
    c=0
    for t in ts:
        k=('3He' if t=='3He' and pb=='lead' else 'none')+' '+pb
        d,b,v,n,en=[],[],[],[],[]
        for x in('soft','hard'):
            for w in TW: a=D[t,x,w]; e=E.loc[(k,x,w)]; d.append(a[0]);b.append(a[1]);v.append(a[2]);n.append(e.n);en.append(e.e)
        d,b,v,n,en=map(np.array,(d,b,v,n,en)); C=np.diag(v**2+(f*en)**2+(.05*d)**2)+.01*np.outer(b,b)
        for i,s in((slice(0,3),.03),(slice(3,6),.08)): C[i,i]+=s*s*np.outer(d[i],d[i])
        r=d-b-f*n; c+=r@np.linalg.solve(C,r)
    return c
F=np.arange(0,40.01,.1); o=[]
for ts in(['none'],['B4C'],['3He'],['none','B4C','3He']):
    for pb in('nolead','lead'):
        c=np.array([chi(ts,pb,f) for f in F]); i=c.argmin(); ok=F[c<c[i]+1]; g=lambda f:c[int(round(f*10))]
        o.append(dict(targets='+'.join(ts),lead=pb,f=F[i],lo=ok[0],hi=ok[-1],chi2=c[i],ndf=6*len(ts)-1,chi2_f0=c[0],chi2_f1=g(1),chi2_f5=g(5)))
R=pd.DataFrame(o); R.to_csv(W+'fitf.csv',index=False); print(R.round(1).to_string(index=False))
for pb in('nolead','lead'):
    f=R[(R.targets=='none')&(R.lead==pb)].f.iloc[0]; print(pb,'none, f',f,[(x,w,round(D['none',x,w][0]),round(D['none',x,w][1]+f*E.loc[('none '+pb,x,w)].n)) for x in('soft','hard') for w in TW])
