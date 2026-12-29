"""anas.py -- the runs S1 (upper limits of the photos) and S3 (130 kg steel posts): hard and soft pulses from the added or retagged parts, time shape, wall share, shares with a second pulse; captures per part and time. Only beam neutrons of 1 meV - 2 eV; factor 1/f_th from the condor runs. -> s_sum.csv, s_time.csv"""
import sys; sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic4/hard'); from lib import *; import csv,glob,re
WL=pd.read_csv(ll.H+'tables/wall.csv').set_index('grp'); six=['A1','A2','B2','C1','C2','D1']; AW=dict(A=29.,B=37.,C=40.,D=40.); T=(1.0079,4,7,11,19.95); NR=6; HD='/media/ucla/work/ntof_pass2/holistic4/hard/'
VR=pd.read_csv('variants.csv'); GR={}
for r in VR.itertuples(): GR[r.id]=r.why.split(':')[0].split(' x 2')[0]
def load(tags,off=0):
    O=defaultdict(list); cap=defaultdict(float)
    for j,t in enumerate(tags):
        a=uproot.open(f'sim/{t}_clu.root')['clu'].arrays(['ev','p','g','arm','t','kind','Z','vol'],library='np'); V={int(r['vol']):r['name'] for r in csv.DictReader(open(f'sim/{t}_vols.csv'))}
        a['ev']=a['ev'].astype(np.int64)+j*10**9; a['name']=np.array([V.get(v,'').split('#')[0] for v in a['vol']],dtype=object)
        for k in a: O[k].append(a[k])
        for r in csv.DictReader(open(f'sim/{t}_tally.csv')):
            b=int(r['tb'])
            if r['kind']=='1' and 25<=b<=35: cap[r['name'].split('#')[0],int(r['Z']),b]+=float(r['n'])*(.45 if b==35 else 1)
    x={k:np.concatenate(v) for k,v in O.items()}; o=np.lexsort((x['t'],x['ev'])); return {k:v[o] for k,v in x.items()},cap
def meas(x,w0,src,seed=2,late=True):
    """R[src,quantity], variances"""
    ms=x['t']/1e6; N=len(ms); rng=np.random.default_rng(seed); R=defaultdict(float); R2=defaultdict(float); key=x['ev']
    for r in range(NR):
        e=np.zeros((N,2)); wl=np.zeros(N,bool); inb=np.zeros((N,2),bool)
        for arm,A in enumerate('DBAC'):
            k=x['arm']==arm
            for i in(0,1): b=f'{A}{i+1}'; v=np.maximum(x['p'][k,i],1e-3); e[k,i]=np.where(x['p'][k,i]>1e-3,smear(v,rng.normal(size=k.sum()),P.a[b],P.b[b]),0); inb[k,i]=b in six
            for i in range(4): g=f'{A}{i+1}'; wl[k]|=np.where(x['g'][k,i]>1e-3,smear(np.maximum(x['g'][k,i],1e-3),rng.normal(size=k.sum()),WL.a[g],WL.b[g]),0)*WL.k[g]>AW[A]
        oth=np.zeros(N,bool); m=e.max(1)
        for s in range(1,5): u=(key[s:]==key[:-s])&(np.abs(ms[s:]-ms[:-s])<2e-5)&(x['arm'][s:]!=x['arm'][:-s]); oth[:-s]|=u&(m[s:]>.8); oth[s:]|=u&(m[:-s]>.8)
        for i in(0,1):
            E=e[:,i]; w=w0*np.where(x['kind']==1,LU[x['Z'],np.minimum((E*2).astype(int),23)],1.); q=(ms>T[0])&(ms<T[-1])&(x['kind']!=3)
            Q=dict(soft=q&(E>1)&(E<1.75),hard=q&(E>3)&(E<7),s6=q&inb[:,i]&(E>3)&(E<8),p6=q&inb[:,i]&(E>3)&(E<8)&wl,same=q&(E>3)&(E<7)&(e[:,1-i]>.8),oth=q&(E>3)&(E<7)&oth,**{f'h{z}':q&(E>3)&(E<7)&(ms>=T[z])&(ms<T[z+1]) for z in range(4)})
            for n,k in Q.items():
                for g in np.unique(src): kk=k&(src==g); R[g,n]+=w[kk].sum()/NR; R2[g,n]+=(w[kk]**2).sum()/NR
    return R,R2
if __name__=='__main__':
    S=[]; TT=[]; W0=ana.npulse(.001,2)
    for per in('none','B4C','3He'):
        z=dict(np.load(HD+f'mc_{per}.npz',allow_pickle=True)); E=z['p'].max(1); q=(z['ms']>1.0079)&(z['ms']<19.95)&(E>3)&(E<7)&(z['kind']==1); fth=z['w'][q&(z['lo']<.01)].sum()/z['w'][q].sum(); qf=q&(z['Z']==26); fth26=z['w'][qf&(z['lo']<.01)].sum()/z['w'][qf].sum()
        for v in('S1','S3'):
            tags=[os.path.basename(f)[:-10] for f in sorted(glob.glob(f'sim/{v}_{per}_*_tally.csv'))]
            if not tags: continue
            n=sum(int(re.search(r'events (\d+)',open(f'logs/{t}.log').read()).group(1)) for t in tags); x,cap=load(tags); w0=W0/n/1.
            src=np.array(['steel posts' if s.startswith('xfe3') else 'screws, PMT shields' if s.startswith('xfe1') else GR.get(s,'rest') if v=='S1' else 'rest' for s in x['name']]); R,R2=meas(x,w0,src)
            for g in np.unique(src):
                e=lambda a:np.sqrt(R2[g,a]); h=max(R[g,'hard'],1e-9); s=max(R[g,'s6'],1e-9)
                nm=lambda s:'steel posts' if s.startswith('xfe3') else 'screws, PMT shields' if s.startswith('xfe1') else GR.get(s,'rest') if v=='S1' else 'rest'
                S.append(dict(per=per,var=v,n=n,src=g,soft=R[g,'soft'],hard=R[g,'hard'],e_hard=e('hard'),e_soft=e('soft'),P=R[g,'p6']/s,eP=e('p6')/s,same=R[g,'same']/h,esame=e('same')/h,other=R[g,'oth']/h,eother=e('oth')/h,**{f'h{k}':R[g,f'h{k}'] for k in range(4)},cap=w0*sum(c for (a,Z,b),c in cap.items() if nm(a)==g),capFe=w0*sum(c for (a,Z,b),c in cap.items() if nm(a)==g and Z==26),fth=fth,fth26=fth26))
            for (a,Z,b),c in cap.items():
                if a.startswith('xfe') and Z==26: TT.append(dict(per=per,var=v,part=a,tb=b,cap=w0*c,e=w0*c**.5))
    S=pd.DataFrame(S); S.to_csv('s_sum.csv',index=False); pd.DataFrame(TT).to_csv('s_time.csv',index=False); print(S.round(3).to_string())
