import glob,re,numpy as np,pandas as pd,uproot,ana10 as A
T='eos/test/'; fam=lambda m:re.sub(r'_[\d.e-]+$','',m); H=lambda f:pd.read_csv(f)
hand=dict(H=.42,Al=.037,Si=.26)
print('1) shares'); 
for f in sorted(glob.glob(T+'*_tally.csv.gz')):
    d=H(f); d=d[d.kind==1]; o=[]
    for m,zz in(('R_concrete_2.35',(1,13,14,26)),('R_Al_2.7',(13,25))): q=d[d.mat==m].groupby('Z').n.sum(); o.append(' '.join(f'{q.get(z,0)/max(q.sum(),1):.3f}' for z in zz)+f' (n {q.sum()})')
    print(f.split('/')[-1][:-13].ljust(16),' | '.join(o))
print('2) old inputs, 11.4.1 against ROOM1227 production (all jobs), per neutron')
for t,d,p in(('old_nph_th_000','nplate','nph_th'),('old_npn_e0_000','nplate','npn_e0'),('old_b4n_e5_000','b4n','b4n_e5')):
    fs=sorted(glob.glob(A.O3+f'eos/{d}/{p}_*_tally.csv.gz')); a=H(T+t+'_tally.csv.gz'); b=pd.concat([H(f) for f in fs]); J=A.jobs(A.O3+f'condor/{d}.sub'); nb=sum(J[f.split('/')[-1][:-13]]['n'] for f in fs)/1e6
    def row(n,ma,mb): x,y=a[ma].n.sum(),b[mb].n.sum()/nb; e=(x/max(y,1e-9))*(1/max(x,1)+1/max(y*nb,1))**.5; print(f'  {t[4:10]} {n:26s} {x:9.0f} {y:9.0f}  {x/y:.3f} +- {e:.3f}  pull {(x/y-1)/e:.1f}')
    S=lambda d,k,z,s:(d.kind==k)&(d.Z==z)&((d.tag=='setup')==s)
    row('all captures',a.kind==1,b.kind==1)
    for n,k,z,s in(('setup capt H',1,1,1),('setup capt Al',1,13,1),('setup capt N',1,7,1),('3He(n,p)',2,2,1),('10B/11B setup',2,5,1),('10B room',2,5,0),('room capt H',1,1,0),('room capt Al',1,13,0),('room capt Mn',1,25,0),('room capt Pb',1,82,0)):
        if b[S(b,k,z,s)].n.sum()>50: row(n,S(a,k,z,s),S(b,k,z,s))
print('3) false 36Ar'); 
for f in sorted(glob.glob(T+'*_clu.root')):
    t=f.split('/')[-1][:-9]; d=H(f[:-9]+'_tally.csv.gz'); g=H(f[:-9]+'_gas.csv.gz'); c=uproot.open(f)['clu'].arrays(['p','g','kind','Z','A'],library='np'); m=(c['kind']==2)&(c['Z']==18); q=d[(d.kind==2)&(d.Z==18)]; cc=d[(d.kind==1)&(d.Z==18)]; z=g[(g.kind==2)&(g.Z==18)]
    print(t.ljust(16),'Ar kind 2',q.n.sum(),dict(q.groupby('mat').n.sum()),'captures on Ar',cc.n.sum(),'| clusters from it',m.sum(),'p>1',(c['p'][m].max(1)>1).sum() if m.sum() else 0,'of',(c['p'].max(1)>1).sum(),'| gas keV false/all %.0f/%.0f'%(z.keV.sum(),g[g.kind==-1].keV.sum()))
