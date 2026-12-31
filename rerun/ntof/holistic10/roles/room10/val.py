"""val.py -- validation. a) old inputs with the new build (Geant4 11.4.3, desktop) against ROOM1227 (11.2, lxplus); b) places and numbers of captures with the new inputs against holistic7/absnum."""
import sys,glob,os,numpy as np,pandas as pd,uproot; sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic3/room'); import ana
R='/media/ucla/work/ntof_pass2/'; O=R+'holistic10/room10/out/'
def tal(fs):
    d=pd.concat([pd.read_csv(f) for f in fs]); d=d[d.kind.isin([1,2])]; d['near']=np.where(d.tag=='setup','setup','room'); return d.groupby(['near','kind','Z']).n.sum()
def clu(fs):
    n=[0,0,0,0]
    for f in fs:
        a=uproot.open(f)['clu'].arrays(['p','g','t','kind'],library='np'); n[0]+=len(a['t']); p=a['p'].max(1); e=(a['t']>1e6)&(a['t']<2e7)&(a['kind']!=3); n[1]+=(e&(p>1)&(p<1.75)).sum(); n[2]+=(e&(p>3)&(p<7)).sum(); n[3]+=((a['kind']==3)&(a['g'].max(1)>.3)).sum()
    return np.array(n,float)
print('a) OLD INPUTS: per 1e6 neutrons, new build / ROOM1227')
for t,n,d,p,m in(('ohe_th',3e5,'nplate','nph_th',1e6),('ohe_e5',2e5,'nplate','nph_e5',1e6),('ono_th',4e5,'nplate','npn_th',1e6),('ob4_th',4e5,'b4n','b4n_th',1e6)):
    if not os.path.exists(O+t+'_clu.root'): print(t,'missing'); continue
    fs=sorted(glob.glob(f'{R}holistic3/room/eos/{d}/{p}_*_tally.csv.gz')); a,b=tal([O+t+'_tally.csv.gz']),tal(fs); q=pd.DataFrame(dict(a=a,b=b)).fillna(0); q['new']=q.a/n*1e6; q['old']=q.b/len(fs)/m*1e6; q['ratio']=q.new/q.old; q['err']=q.ratio*np.sqrt(1/q.a.clip(1)+1/q.b.clip(1)); q=q[q.a+q.b>0]; q=q[q.old/1e6*n>150]; q['pull']=(q.ratio-1)/q.err
    print(t); print(q[['new','old','ratio','err','pull']].round(3).to_string()); c,e=clu([O+t+'_clu.root']),clu(sorted(glob.glob(f'{R}holistic3/room/eos/{d}/{p}_*_clu.root'))); r=c/n/(e/len(fs)/m); print('  clusters, soft, hard, activity: ratio',r.round(3),'+-',(r*np.sqrt(1/np.maximum(c,1)+1/e)).round(3))
print('b) NEW INPUTS')
f=O+'nhe_th_clu.root'
if os.path.exists(f):
    d=uproot.open(f)['cap'].arrays(library='pd'); N=4e5; W=ana.npulse(.001,2)/N; vol=pd.read_csv(O+'nhe_th_vols.csv').set_index('vol').name; d['v']=d.vol.map(vol); L=19.65; d['ta']=L/np.sqrt(2*d.E0*1.602177e-19/1.674927e-27)*1e3; n,e=ana.NF,ana.EF
    beam=lambda a,b:ana.npulse(*(5.227e-3*(L*1e3/np.array([b,a]))**2/1e6*1e0))   # E[eV]=5.227e-3 (L/t)^2, t in ms -> v=L/t*1e3 m/s
    E=lambda t:.5*1.674927e-27*(L/(t*1e-3))**2/1.602177e-19
    al=d[(d.v=='He3Cap_Al')&(d.Z==13)]; he=d[(d.v=='He3Gas')&(d.w==50)]
    print('Al captures in the capsule 3-16 ms per 7e12 p: %.0f +- %.0f (absnum 6690, ref7 6700, with bound hydrogen 6535)'%(W*al.ta.between(3,16).sum(),W*al.ta.between(3,16).sum()**.5))
    for a,b in((3,8),(8,40)): print('3He share %g-%g ms %.4f +- %.4f'%(a,b,50*W*he.ta.between(a,b).sum()/ana.npulse(E(b),E(a)),50*W*he.ta.between(a,b).sum()**.5/ana.npulse(E(b),E(a))))
    for nm,q in(('Al',al),('3He',he)): print(nm,len(q),'mean x y z',q[['x','y','z']].mean().round(2).tolist(),'+-',(q[['x','y','z']].std()/len(q)**.5).round(2).tolist(),'rms',q[['x','y','z']].std().round(2).tolist())
    p=pd.read_parquet(R+'holistic7/absnum/pts_turned.parquet'); w=p.weight; print('absnum Al, turned: ',[round((p[c]*w).sum()/w.sum(),2) for c in('cap_x','cap_y','cap_z')],'n',len(p), 'energies',p.neutron_E_eV.min(),p.neutron_E_eV.max())
    q=al[(al.E0>p.neutron_E_eV.min())&(al.E0<p.neutron_E_eV.max())]; print('same energies here',q[['x','y','z']].mean().round(2).tolist(),'+-',(q[['x','y','z']].std()/len(q)**.5).round(2).tolist())
