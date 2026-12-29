"""nb3.py [al=12] [ov=<tag>] -- neighbour pairs again, with the digitised efficiency for a SECOND electron (by energy and place) in A, C and D, and the digitised angle errors of electrons in D. Second-arm weight = eff[y] (pairs2: from own triggers) x rel_y(ke, um), rel = digitised efficiency at that energy and x / digitised efficiency of own-trigger electrons. B: no digitiser, unchanged.
Printed: ring 20-60 mm (control) and < 20 mm, per pair: seen, old model, new model with (1) efficiency only, (2) efficiency + angle errors. -> nb3{tag}.csv"""
import sys,os; HERE=os.getcwd(); P2='/media/ucla/work/ntof_pass2/holistic4/pairs2'; sys.path.insert(0,P2); AR=sys.argv[1:]; OPT=dict(x.split('=') for x in AR if '=' in x); sys.argv=[sys.argv[0]]+[x for x in AR if x[:3]=='al=']; os.chdir(P2)
import simlib,model3 as M3; from model3 import *; import lib; TG=OPT.get('ov','')
src=open('simlib.py').read().replace("pd.DataFrame(dict(open=","pd.DataFrame(dict(vax=np.where(b,vax,999.).astype('f4'),open=").replace("e[m]=err(T[m],l,rng,kind,s)","e[m]=ERR(T[m],l,rng,kind,s,j['ke'+i].to_numpy(float)[k][m])"); ns={}; exec(src,ns); base=ns['err']
EV={a:pd.read_parquet(f'{HERE}/dig/ev_{a}{TG if a=="D" else ""}.parquet') for a in 'ACD'}; KE=[0,1,2,3,4.5,6,20]; UB=np.array([-250,-120,-60,0,60,120,250]); REL={}
for a,v in EV.items():
    s=v[v.wmv>12]; own=v[v.tr].found.mean(); ke=np.array([s.found[(s.ke>=x)&(s.ke<y)].mean() for x,y in zip(KE[:-1],KE[1:])]); f0=ke[np.digitize(s.ke,KE)-1]; ub=np.array([s.found[(s.um>=x)&(s.um<y)].sum()/f0[(s.um>=x)&(s.um<y)].sum() for x,y in zip(UB[:-1],UB[1:])]); REL[a]=(ke/own,ub,own,s.found.mean()/own); print(a,'own-trigger efficiency %.3f, second/own %.3f'%(own,REL[a][3]),'by energy',(ke/own).round(3),'by x',ub.round(3))
MODE='old'
def ERR(T,l,rng,kind,s,ke):
    if MODE!='full' or l!='D': return base(T,l,rng,kind,s)
    v=EV['D']; v=v[v.found&(v.wmv>12)]; b=np.digitize(v.ke,KE); c=np.digitize(ke,KE); e=np.zeros((len(ke),2)); X=v[['ex','ey']].to_numpy()-v[['ex','ey']].median().to_numpy()
    for q in np.unique(c): i=np.flatnonzero(b==q); i=i if len(i)>20 else np.arange(len(v)); m=c==q; e[m]=X[rng.choice(i,m.sum())]
    return e
S12=float(OPT.get('s12',.015)); ns['ERR']=ERR; _s=ns['smear']; M3.smear=lambda j,kind='cos',s=0.,**k:_s(j,kind,S12 if 'rep' in k else s,**k); R=M3.build(); eff={a:min(EFFD[a]/(.82*R['share'][a]),1.) for a in 'ABCD'}
def rel(z,y):
    if y not in REL: return np.ones(len(z))
    ke,ub,_,_=REL[y]; i=np.clip(np.digitize(z.ke2,KE)-1,0,5); a={'A':2,'C':3,'D':0}[y]; UH=np.array([[0,0,-1],[0,0,1],[1,0,0],[-1,0,0.]]); u=(z[['gx2','gy2','gz2']].to_numpy(float)*UH[z.arm2]).sum(1)+{'A':16.35,'C':17.3,'D':15.5}[y]+z.tu2.to_numpy(float)*(35.1-z.w_lo2.to_numpy(float)); return ke[i]*ub[np.clip(np.digitize(u,UB)-1,0,5)]
d=lib.load(); d=d[d.w>=0].drop_duplicates(['run','sub','pid','inn','off']); O=[]; REG=pd.read_csv('region.csv').set_index('pair'); os.chdir(HERE)
for p in [p for p in PAIRS if p not in OPP]:
    T={}
    for md in ('old','eff','full'):
        MODE=md
        for k in ('b12','al'):
            j,den,Nd=R[k]
            for x,y in (p,p[::-1]):
                z=j if md=='old' else j.assign(wt=j.wt*rel(j,y)); T[md,k,x]=M3.twoe(z,den,Nd,x,y)
    for s in range(3):
        if 'D' in p and s<2: continue
        q=d[(d.w==s)&(d.pair==p)&d.base]
        for rg in ((0,20),(20,60)):
            c=lambda z:(z.vax>=rg[0])&(z.vax<rg[1]); r=dict(pair=p,win='%d-%d'%TW[s],ring='%d-%d'%rg,seen=int((q.inn&c(q)).sum()),unrel=(q.off&c(q)).sum()*16/450)
            for md in ('old','eff','full'):
                t=v=0
                for k in ('b12','al'):
                    for x,y in (p,p[::-1]): m=T[md,k,x]; m=m[c(m)]; f=(SHB if k=='b12' else SHC)[x,s]*EE(x,s)*K[x,s]*eff[y]; t+=f*m.w.sum(); v+=f*f*(m.groupby('id').w.sum()**2).sum()
                r[md]=t; r['e_'+md]=v**.5
            O.append(r)
O=pd.DataFrame(O); O.to_csv(f"nb3_{TG}_s{S12}.csv",index=False); pd.set_option('display.width',200); print(O.round(2).to_string())
for rg in ('20-60','0-20'):
    for nm,q in (('with D',O[O.pair.str.contains('D')]),('without D',O[~O.pair.str.contains('D')]),('all neighbours',O)):
        q=q[q.ring==rg]; n=q.seen.sum()-q.unrel.sum(); print(rg,nm,'seen %d - %.1f;'%(q.seen.sum(),q.unrel.sum()),'; '.join('%s %.1f -> ratio %.2f +- %.2f (data) +- %.2f (sim)'%(md,q[md].sum(),n/q[md].sum(),np.sqrt(q.seen.sum())/q[md].sum(),n/q[md].sum()*np.sqrt((q['e_'+md]**2).sum())/q[md].sum()) for md in ('old','eff','full')))
