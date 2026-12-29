"""wt.py TAG:N ... -- chlorine captures in the PVC on walls and bars: hard/soft per pulse, P(wall), bar-bar share, time shape, spectrum -> wt.csv, wt_sel.npz"""
from lib import *; import csv
WL=pd.read_csv(ll.H+'tables/wall.csv').set_index('grp'); six=['A1','A2','B2','C1','C2','D1']; AW=dict(A=29.,B=37.,C=40.,D=40.); O=defaultdict(list); per=sys.argv[1]; NT=0
for j,s in enumerate(sys.argv[2:]):
    t,n=s.split(':'); NT+=int(n); a=uproot.open(f'sim/{t}_clu.root')['clu'].arrays(['ev','p','g','arm','t','kind','Z','vol'],library='np'); V={int(r['vol']):r['name'] for r in csv.DictReader(open(f'sim/{t}_vols.csv'))}
    a['ev']=a['ev'].astype(np.int64)+j*10**9; a['src']=np.array(['wall' if V.get(v,'').startswith('WallTape') else 'bar' if V.get(v,'').startswith('BackScintTape') else 'rest' for v in a['vol']])
    for k in a: O[k].append(a[k])
x={k:np.concatenate(v) for k,v in O.items()}; w0=ana.npulse(.001,2)/NT; ms=x['t']/1e6; rng=np.random.default_rng(2); T=(1.0079,4,7,11,19.95); NR=6; R=defaultdict(float); R2=defaultdict(float); SP=defaultdict(lambda:np.zeros(18)); EB=np.linspace(0,9,19)
key=x['ev']; o=np.lexsort((x['t'],key)); x={k:v[o] for k,v in x.items()}; ms=ms[o]; key=x['ev']; N=len(key)
for r in range(NR):
    e=np.zeros((N,2)); wl=np.zeros(N,bool); inb=np.zeros((N,2),bool)
    for arm,A in enumerate('DBAC'):
        k=x['arm']==arm
        for i in(0,1): b=f'{A}{i+1}'; v=np.maximum(x['p'][k,i],1e-3); e[k,i]=np.where(x['p'][k,i]>1e-3,smear(v,rng.normal(size=k.sum()),P.a[b],P.b[b]),0); inb[k,i]=b in six
        for i in range(4): g=f'{A}{i+1}'; wl[k]|=np.where(x['g'][k,i]>1e-3,smear(np.maximum(x['g'][k,i],1e-3),rng.normal(size=k.sum()),WL.a[g],WL.b[g]),0)*WL.k[g]>AW[A]
    oth=np.zeros(N,bool); m=e.max(1)
    for s in range(1,5): u=(key[s:]==key[:-s])&(np.abs(ms[s:]-ms[:-s])<2e-5)&(x['arm'][s:]!=x['arm'][:-s]); oth[:-s]|=u&(m[s:]>.8); oth[s:]|=u&(m[:-s]>.8)
    for src in('wall','bar','rest'):
        for i in(0,1):
            E=e[:,i]; w=w0*np.where(x['kind']==1,LU[x['Z'],np.minimum((E*2).astype(int),23)],1.); q=(x['src']==src)&(ms>T[0])&(ms<T[-1])&(x['kind']!=3); SP[src]+=np.histogram(E[q],EB,weights=w[q])[0]/NR
            for n,k in dict(soft=q&(E>1)&(E<1.75),hard=q&(E>3)&(E<7),s6=q&inb[:,i]&(E>3)&(E<8),p6=q&inb[:,i]&(E>3)&(E<8)&wl,same=q&(E>3)&(E<7)&(e[:,1-i]>.8),oth=q&(E>3)&(E<7)&oth,**{f'h{z}':q&(E>3)&(E<7)&(ms>=T[z])&(ms<T[z+1]) for z in range(4)}).items(): R[src,n]+=w[k].sum()/NR; R2[src,n]+=(w[k]**2).sum()/NR
out=[]
for src in('wall','bar','rest'):
    h=R[src,'hard']; s=R[src,'s6']; e=lambda n,d:R2[src,n]**.5/d; out.append(dict(per=per,src=src,soft=R[src,'soft'],hard=h,e_hard=e('hard',1),P=R[src,'p6']/s,eP=e('p6',s),same=R[src,'same']/h,esame=e('same',h),other=R[src,'oth']/h,eother=e('oth',h),**{f'h{z}':R[src,f'h{z}'] for z in range(4)}))
d=pd.DataFrame(out); print(NT); print(d.round(4).to_string()); d.to_csv(f'wt_{per}.csv',index=False); np.savez(f'wt_{per}.npz',EB=EB,**{k:v for k,v in SP.items()})
