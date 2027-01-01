"""sim.py [modes] -- own Geant4: partners of hard pulses (3-7 MeV) and of tracks on / off the capsule (all four arms with |tan| < .5, own trigger probability); partner plastic > .5, wall > .3 MeV in another arm of the event -> sim.csv"""
import sys,glob,re,numpy as np,pandas as pd,uproot; from ntof_calorimetry import scint_cal as sc
B='/home/dylan/.claude-alexandra/jobs/8c4d8ffe/tmp/refcoinc10/run/'; ARM='DBAC'; OP=np.array([1,0,3,2]); GAP=np.array([26.7,31.4,27.7,29.1]); K4=['P nb','P op','W nb','W op']; rows=[]
def smear(x,r,per):
    n=len(x['arm']); p=np.zeros((n,2)); g=np.zeros((n,4))
    for a in range(4):
        for b in(0,1): m=np.flatnonzero((x['arm']==a)&(x['p'][:,b]>.15)); nm=ARM[a]+str(b+1); p[m,b]=sc.plastic_MeV(sc.smear_mV(x['p'][m,b].astype(float),nm,r,period=per),nm,period=per)[0] if len(m) else 0
        for h in range(4): m=np.flatnonzero((x['arm']==a)&(x['g'][:,h]>.05)); nm=ARM[a]+str(h+1); g[m,h]=sc.wall_MeV(sc.smear_wall_mV(x['g'][m,h].astype(float),nm,r),nm)[0] if len(m) else 0
    return p,g
def part(ev,arm,cnt,T):
    """partners of clusters T: counts [len(T),4]"""
    o=np.argsort(ev,kind='stable'); a=np.searchsorted(ev[o],ev[T]); b=np.searchsorted(ev[o],ev[T],'right'); Y=np.zeros((len(T),4))
    n=b-a; i=np.repeat(np.arange(len(T)),n); j=o[np.arange(n.sum())-np.repeat(np.cumsum(n)-n,n)+np.repeat(a,n)]; m=arm[T[i]]!=arm[j]; i,j=i[m],j[m]; op=(OP[arm[T[i]]]==arm[j]).astype(int); np.add.at(Y,(i,op),cnt[j,0]); np.add.at(Y,(i,2+op),cnt[j,1]); return Y
def run(mode,per='prod',elo=0,ehi=99,NR=10,Dlo=0,Dhi=1e9,tag=(3,7)):
    F=[f for f in sorted(glob.glob(B+f'g_{mode}_*_clu.root')) if 'Run Summary' in open(f.replace('_clu.root','.log')).read()]; A={k:[] for k in('hard','on','off','0-20','20-40','40-80','80-160','160-400')}; r=np.random.default_rng(4)
    for f in F:
        sd=re.search(r'_(\d+)_clu',f)[1]; x=uproot.open(f)['clu'].arrays(['ev','arm','t','p','g','ntr','u','v','tu','tv'],library='np'); e=x['ev']; arm=x['arm'].astype(int)
        q=None if mode[:3]=='b12' else np.load(B+f's_{mode}_{sd}.npz'); w=np.ones(len(e)) if q is None else q['w'][e]/len(F); gr=e+10**8*int(sd) if q is None else q['pt'][e]; s=np.ones(len(e),bool) if q is None else (q['E'][e]>elo)&(q['E'][e]<ehi)&(q['D'][e]>Dlo)&(q['D'][e]<Dhi)
        px=x['u']+x['tu']*GAP[arm]-239.6*x['tu']; tr=(x['ntr']>0)&(np.abs(x['tu'])<.5)&(np.abs(x['tv'])<.5)&s; pr=np.zeros(len(e))
        for a in range(4): k=np.flatnonzero(tr&(arm==a)); pr[k]=np.mean([np.asarray(sc.triggers(x['p'][k].astype(float),x['g'][k].astype(float),ARM[a],r,period='prod')[0]) for _ in range(10)],0) if len(k) else 0
        tr&=pr>0
        for _ in range(NR):
            p,g=smear(x,r,per); cnt=np.c_[(p>.5).sum(1),(g>.3).sum(1)]
            for b in(0,1): T=np.flatnonzero(s&(p[:,b]>tag[0])&(p[:,b]<tag[1])); A['hard'].append((gr[T],arm[T],w[T]/NR,part(e,arm,cnt,T)))
            for nm in list(A)[1:]: l,h={'on':(0,40),'off':(40,1e9)}.get(nm) or map(int,nm.split('-')); T=np.flatnonzero(tr&(np.abs(px)>=l)&(np.abs(px)<h)); A[nm].append((gr[T],arm[T],w[T]*pr[T]/NR,part(e,arm,cnt,T)))
    out=[]
    for nm,L in A.items():
        if not L: continue
        gr,ar,w,Y=[np.concatenate(z) for z in zip(*L)]
        for sel,sn in((np.ones(len(ar),bool),'all arms'),(ar>1,'A C')):
            W=w[sel].sum(); 
            if W<=0: continue
            neff=W**2/(pd.Series(w[sel]).groupby(gr[sel]).sum()**2).sum(); S=(w[sel][:,None]*Y[sel]).sum(0)/W; res=(Y[sel]-S)*w[sel][:,None]; er=np.sqrt((pd.DataFrame(res).groupby(gr[sel]).sum()**2).sum().to_numpy())/W; n=sel.sum()/NR
            out.append(dict(mode=mode,E=f'{elo}-{ehi}',D=f'{Dlo:.0f}-{Dhi:.0f}',tag=nm+(f' {tag[0]}-{tag[1]}' if nm=='hard' else ''),arms=sn,n=round(n),neff=round(neff),**{k:round(100*a,3) for k,a in zip(K4,S)},**{'e '+k:round(100*a,3) for k,a in zip(K4,er)},all=round(100*S.sum(),3),hitsPnb=round((Y[sel][:,0]>0).sum()/NR,1)))
    return out
if __name__=='__main__':
    pd.set_option('display.width',260); M=sys.argv[1:] or ['b12cap','one','onefar','mix','cap','cl','h']; O=[]
    for m in M:
        O+=run(m)
        if m in('one','onefar'):
            for lo,hi in((4,6),(6,8),(8,9.5)): O+=run(m,elo=lo,ehi=hi,NR=4)
        if m=='one': O+=run(m,Dhi=600,NR=4)+run(m,Dlo=600,NR=4)
    O=pd.DataFrame(O); O.to_csv('sim.csv',index=False); print(O.to_string())
