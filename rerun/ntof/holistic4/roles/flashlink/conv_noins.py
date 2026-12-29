"""conv_noins.py -- hall_g4 runs with and without the lead insert, same primaries (a3, a4 slices present in both) -> record files for --flash-ps, field particles only; prints the fluence at r 5-50 cm. Weights raw (red.py applies 0.5)."""
import sys,os,glob,json,numpy as np; sys.path.insert(0,'/home/dylan/PycharmProjects/nTof_x17/ntof_gamma_flash/hall_g4'); from records import REC
T=os.path.expanduser('~/.claude/jobs/22d6414e/tmp/flashlink/'); H='/media/ucla/work/nTof_x17/gamma_flash/hall_g4/'; S=json.load(open(H+'source/source_summary.json'))['classes']
D={'noins':T+'noins/','ins':H+'runs/ours_shielding/'}
def load(k,names):
    n={};X=[]
    for x in names:
        j=json.load(open(D[k]+x+'.json')); c=x.split('_')[0]; n[c]=n.get(c,0)+j['events']; X.append((c,np.fromfile(D[k]+x+'.rec',REC),j))
    o=[]
    for c,d,j in X: d=d[d['kind']==0].copy(); d['w']*=S[c]['n_kept']/n[c]; v=np.array(j['volumes']+['none']); o.append((d,v[d['cvol']],v[d['fvol']]))
    return np.concatenate([x[0] for x in o]),np.concatenate([x[1] for x in o]),np.concatenate([x[2] for x in o]),n
if __name__=='__main__':
    a=sorted(os.path.basename(f)[:-5] for f in glob.glob(D['noins']+'*.json')); names=[x for x in a if os.path.exists(D['ins']+x+'.json')]
    for x in a:
        if x in names: print(x,json.load(open(D['noins']+x+'.json'))['events'],json.load(open(D['ins']+x+'.json'))['events'])
    for k in D:
        d,c,f,n=load(k,names); r=np.hypot(d['x'],d['y']); ib=(r<4)&(d['gen']==0)&(f=='none'); m=~ib&(d['z']<1890.5)&(r>5)&(r<50); A=np.pi*(2500-25); w=d['w']*.5/A
        print(k,n,'records',len(d),*[f"{nm} {(w[m&q]).sum():.1f}+-{((w[m&q])**2).sum()**.5:.1f}" for nm,q in {'n .1-10':(d['pdg']==2112)&(d['E']>.1)&(d['E']<10),'n 10-100':(d['pdg']==2112)&(d['E']>=10)&(d['E']<100),'n >100':(d['pdg']==2112)&(d['E']>=100),'p':d['pdg']==2212,'g':d['pdg']==22}.items()],'/cm2')
        d=d[~ib]; p=np.random.default_rng(1).permutation(len(d)); d=d[p]
        np.savetxt(T+f'ps_{k}.txt',np.column_stack([d['pdg'],d['E'],d['x'],d['y'],d['z'],d['ux'],d['uy'],d['uz'],d['t'],d['w'],np.zeros((len(d),5))]),fmt=['%d']+['%.7g']*4+['%.8g']*3+['%.7g','%.10g']+['%d']*5,header='pdg T_MeV x_cm y_cm h_cm ux uy uz t_ns w cc fc cproc src ib'); print('wrote',k,len(d))
