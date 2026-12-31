"""m5: closure of the photon weights: pulses per capture, element by element, new/old, set-up volumes and hall volumes"""
import numpy as np,pandas as pd
exec(open('/media/ucla/work/ntof_pass2/holistic10/refroom10/m4.py').read().split("D={(l,s)")[0].replace("dict(Z=Z[k],","dict(Z=Z[k],reg=x['reg'][q][k],"))
B=lambda b:1e-3*10**((b-1)/8)
def caps(f):
    t=pd.read_parquet(C+f.replace('.npz','_tal.parquet')); t=t[t.kind==1]; l=np.log(B(t.tb.to_numpy())); W=np.log(10)/8; f_=np.clip((np.minimum(np.log(20),l+W)-np.maximum(np.log(1.008),l))/W,0,1); return t.assign(c=t.nw*f_)
print(caps('new_3He_141.npz').groupby('tag').c.sum()); src=open('/media/ucla/work/ntof_pass2/holistic3/ref3/room2/build.py').read(); exec(src[src.index('REG=['):src.index("if __name__")]); print(REG)
S={}
for l,s,f,p in(('old','3He','old_3He_219.npz','pre'),('new','3He','new_3He_141.npz','pre'),('old','none','old_none_368.npz','none'),('new','none','new_none_171.npz','none'),('new','B4C','new_B4C_224.npz','pre'),('old','B4C','old_B4C_421.npz','pre')):
    d=run(f,p); c=caps(f); c['reg']=[REG.index(region(n,t)) for n,t in zip(c.name,c.tag)]; S[l,s]=(d,c)
tot={2:0,3:0}; N={2:0,3:0}
for grp,sel in(('set-up',lambda q:q.reg<7),('hall',lambda q:q.reg==7)):
    print(grp,' new/old of pulses per capture; hard: raw, both w2, old w2 new w3 ; soft the same')
    for z in(13,14,26,29,6,7,19,20,25):
        o=[]
        for hard in(True,False):
            v={}
            for l in('old','new'):
                h=s2=0.; e=0.; n=0.; h2=h3=0.
                for s in('3He','none','B4C'): d,c=S[l,s]; q=d[sel(d)&(d.Z==z)&(d.hard==hard)]; h+=q.w.sum(); h2+=(q.w*q.l2).sum(); h3+=(q.w*q.l3).sum(); e+=((q.w*(q.l2 if l=='old' else q.l3))**2).sum()*NR; n+=c[sel(c)&(c.Z==z)].c.sum()
                v[l]=(h/n,h2/n,h3/n,e**.5/max(h2 if l=='old' else h3,1e-9),n)
            er=np.hypot(v['old'][3],v['new'][3]); a=[v['new'][0]/v['old'][0],v['new'][1]/v['old'][1],v['new'][2]/v['old'][1]]; o.append('%.2f %.2f %.2f +-%.2f'%(*a,er*a[2]))
            if hard and z!=13:
                for k,i in((2,1),(3,2)): tot[k]+=(np.log(a[i])/np.hypot(er,.1))**2; N[k]+=1
        print('  Z',z,' | '.join(o),' captures old %.0f new %.0f'%(v['old'][4],v['new'][4]))
print('chi2 of ln ratio (10 % model error), hard, not Al: table 11.2.1',tot[2],' table 11.4.3',tot[3],'n',N[2])
