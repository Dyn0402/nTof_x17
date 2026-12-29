"""muon.py -- beam-off cosmic muons (raw trees 224678-684, ref4a's list mu_ev.parquet) against Geant4 muons (sim/c*_arms.parquet, 11.4.3, no rear sheet), bar by bar. Selection: wall group above 1.0 x edge, leading bar.
Response: tube law; k from the two SOURCES only (beam off, like the muons). Widths a,b of spec/plastic_new.csv, checked with x1.3. No 12B. -> muon_final.csv, none"""
from s5 import *; import glob,sys; from ntof_calorimetry import scint_cal as SC
KP=pd.read_csv('kprod.csv').set_index('bar'); SP=pd.read_csv('../spec/plastic_new.csv').set_index('bar'); ksrc={b:KP.k[b]*np.average([KP['Cs 0.48'][b],KP['Y 0.70'][b],KP['Y 1.61'][b]],weights=[1/9,1/9,1/4]) for b in BARS}
GF=pd.read_csv('gains.csv').set_index('bar'); W12=pd.read_csv('trk12b.csv').query('half==2').set_index('bar'); ksrc=GF.k_off.to_dict(); D=pd.read_parquet('../ref4a/mu_ev.parquet'); G4={'D':0,'B':1,'A':2,'C':3}
def spec_mv(L,b): r=SP.loc[b]; return np.where(L<r.L0,r.k*L,r.k*(r.L0+(L-r.L0)/(1+r.c*np.maximum(L-r.L0,0))))
old=pd.read_csv('/media/ucla/work/ntof_pass2/holistic3/xs/nosheet/escale/tables/plastic.csv').set_index('bar')
def resp(which,L,b): return law(ksrc[b]*L,b,VP[b],'P') if which=='tube' else law(ksrc[b]*L,b,VP[b],'F') if which=='noloss' else spec_mv(L,b) if which=='spec' else old.k[b]*L/(1+old.c[b]*L) if which=='old' else ksrc[b]*L
def load_sim(pat='c'):
    O=[];n=0
    for f in sorted(glob.glob(f'sim/{pat}[0-9]_arms.parquet')): O.append(pd.read_parquet(f)); n+=int(open(f.replace('_arms.parquet','_n.txt')).read())
    return pd.concat(O),n
QN=(10,20,30,40,50,60,70,80,88,94)
def run(M,which,ws=1.,lo=4.0,nd=6):
    R=[]; r=np.random.default_rng(1)
    for b in BARS:
        a=b[0]; m=M[M.arm==G4[a]]; u,v=('pL','pR') if b[1]=='1' else('pR','pL'); o=a+str(3-int(b[1])); W=np.stack([SC.smear_wall_mV(m[f'g{i}'].to_numpy(float),f'{a}{i+1}',r)/SC.edge(f'W{a}{i+1}') for i in range(4)],1).max(1); m=m[(W>1)&(m[u]>.5)]
        e=np.tile(m[u].to_numpy(float),nd); eo=np.tile(m[v].to_numpy(float),nd); L=SC._pearson(e,r.normal(size=len(e)),W12.a[b]*ws,W12.b[b]*ws); Lo=SC._pearson(np.maximum(eo,1e-3),r.normal(size=len(eo)),W12.a[o]*ws,W12.b[o]*ws); mm=resp(which,L,b); x=mm[(L>Lo)&(mm>resp(which,np.array(lo),b))]
        d=D[(D.bar==b)&(D.w>1)]; dm=d.mv.to_numpy(); lead=dm/ksrc[b]>d.other.to_numpy()/ksrc[o]; y=dm[lead&(dm>resp(which,np.array(lo),b))]
        qd,qs=np.percentile(y,QN),np.percentile(x,QN); bs=np.std([np.percentile(r.choice(y,len(y)),QN) for _ in range(60)],0)/qd; R+=[dict(which=which,ws=ws,bar=b,q=q,E=np.interp(z,resp(which,np.linspace(0,60,6001),b),np.linspace(0,60,6001)),ratio=w/z,err=s,n=len(y)) for q,w,z,s in zip(QN,qd,qs,bs)]
    return pd.DataFrame(R)
if __name__=='__main__':
    PAT=sys.argv[1] if len(sys.argv)>1 else 'c'; M,n=load_sim(PAT); print('sim muons',n,len(M)); O=pd.concat([run(M,w,s) for w,s in(('tube',1.),('tube',1.15),('linear',1.))]); O.to_csv('muon_final.csv' if PAT=='c' else f'muon_final_{PAT}.csv',index=False); pd.set_option('display.width',250)
    for (w,s),g in O.groupby(['which','ws'],sort=False):
        t=g.pivot(index='bar',columns='q',values='ratio'); t.columns=[f'{x:.1f}' for x in g[g.bar=='A1'].E]; m=t.mean(axis=1); print(w,s); print(t.assign(mean=m,rms=t.sub(m,axis=0).std(axis=1)).round(3).to_string())
