"""b2ana.py -- response to a second track from the overlays of three runs: P(two good tracks) real / digitised, folded with the separation of the simulated found pairs; donors re-weighted so that the share of rescued (head-on) tracks is that of all late tracks (data A 3.31, C 6.27 %; simulation A 2.32, C 3.25 %). Errors: bootstrap over donors. -> b2_ratio.csv"""
import sys,os; os.environ['CSBASE']='x'; sys.path[:0]=['/media/ucla/work/ntof_pass2/holistic2/csecond']; from dgc2 import *; D='/media/ucla/work/ntof_pass2/holistic/digi/'
B=np.array([0,12,24,40,80,120,200,400]); RS={('A','r'):.0331,('C','r'):.0627,('A','d'):.0232,('C','d'):.0325}; rng=np.random.default_rng(9)
def read(a,nm,f,fd):
    r=pd.read_parquet(f).reset_index(drop=True); r=r.loc[:,~r.columns.duplicated()]; d=pd.read_parquet(fd); d['res']=[any(z.get('rescued') for z in json.loads(c)) for c in d.cand]; r['two']=[len(good(c))>=2 for c in r.cand]; r['sep']=np.maximum(abs(r.x0_a-r.x0_b),abs(r.y0_a-r.y0_b)); r['b_']=np.digitize(r.sep,B)-1; r['db']=pd.read_parquet(f,columns=['b']).b.to_numpy(); m=d.set_index('e').res; r['ra']=r.a.map(m).to_numpy(bool); r['rb']=r.db.map(m).to_numpy(bool); r['src']=nm; return r,d
def shares(a):
    p=pd.read_parquet('/media/ucla/work/ntof_pass2/holistic/close/pairb_digi.parquet',columns=['arm','s','wt','fm']); p=p[(p.arm==a)&(p.fm<.85)]; h=np.histogram(p.s,B,weights=p.wt)[0]; return h/h.sum()
def eff(L,a,kind,rw,M=400):
    """L: list of (pairs, donors) sets; returns eff per bin and bootstrap"""
    K=[]; s=np.mean(np.concatenate([d.res for _,d in L])); t=RS[a,kind]; wr,wn=(t/s,(1-t)/(1-s)) if rw else (1,1)
    for i,(r,d) in enumerate(L): K.append(r.assign(ia=[f'{i}_{x}' for x in r.a],ib=[f'{i}_{x}' for x in r.db]))
    r=pd.concat(K); u=np.unique(np.r_[r.ia,r.ib]); ia,ib=np.searchsorted(u,r.ia),np.searchsorted(u,r.ib); w=np.where(r.ra,wr,wn)*np.where(r.rb,wr,wn); bb=r.b_.to_numpy(); two=r.two.to_numpy()*1.; f=lambda g:np.bincount(bb,g*two,7)/np.maximum(np.bincount(bb,g,7),1e-9)
    Z=[]
    for _ in range(M): m=rng.poisson(1,len(u)); Z.append(f(w*m[ia]*m[ib]))
    return f(w),np.array(Z),len(r),s
if __name__=='__main__':
    out=[]; 
    for a in 'AC':
        sh=shares(a); sh[0]=0; sh/=sh.sum(); S={}; 
        for nm,f,fd,k in [('run_145',D+f'bench_{a}_real_s1.parquet',D+f'bench_{a}_real_donors.parquet','r')]+[(x,O+f'b2_{a}_{x}.parquet',O+f'b2_{a}_{x}_donors.parquet','r') for x in ('run_116','run_156')]+[('digi old',D+f'bench_{a}_digi_s1.parquet',D+f'bench_{a}_digi_donors.parquet','d'),('digi new',O+f'b2_{a}_digi.parquet',O+f'b2_{a}_digi_donors.parquet','d')]:
            if os.path.exists(f): S[nm]=(read(a,nm,f,fd),k)
        G={n:([S[n][0]],S[n][1]) for n in S}; G['all real']=([S[n][0] for n in S if S[n][1]=='r'],'r'); G['all digi']=([S[n][0] for n in S if S[n][1]=='d'],'d'); R={}
        for rw in (0,1):
            for n,(L,k) in G.items():
                e,Z,m,s=eff(L,a,k,rw); R[n,rw]=(e@sh,Z@sh); print(a,'rescue re-weighted' if rw else 'as drawn         ',f'{n:9s} pairs {m} rescued donors {100*s:.1f} %','folded eff %.3f ± %.3f'%(e@sh,(Z@sh).std()),e[1:].round(3))
            for n in G:
                if G[n][1]=='r': 
                    for d in ('digi old','all digi'):
                        v=R[n,rw][0]/R[d,rw][0]; er=(R[n,rw][1]/R[d,rw][1]).std(); out.append(dict(arm=a,real=n,digi=d,reweighted=rw,ratio=v,err=er)); print('      ',n,'/',d,'%.3f ± %.3f'%(v,er))
    pd.DataFrame(out).to_csv(O+'b2_ratio.csv',index=False)
