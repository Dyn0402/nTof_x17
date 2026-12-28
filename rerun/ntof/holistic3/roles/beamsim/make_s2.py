"""make_s2.py -- collect the hall_s2 jobs (S1 through collimator, floor plug and floor to the plane L = 1847 cm) into source S2, with a summary table. -> source/S2.npy, S2_summary.csv"""
import sys,glob,json,os; sys.path[:0]=['/home/dylan/PycharmProjects/nTof_x17/ntof_gamma_flash/hall_g4']
import numpy as np,pandas as pd; from records import REC; from make_s1 import REC as OUT
W='/media/ucla/work/ntof_pass2/holistic3/beamsim/'; O=[]; nt=len(np.load(W+'source/S1_ap.npy',mmap_mode='r')); n=0; V=None
for f in sorted(glob.glob('/tmp/beamsim_g4/runs/ap_*.json')):
    j=json.load(open(f)); n+=j['events']; r=np.fromfile(f[:-5]+'.rec',REC); vol=np.array(j['volumes']+['none']); r2=np.zeros(len(r),OUT)
    r2['x'],r2['y'],r2['h']=r['x'],r['y'],1847.; 
    for a in('ux','uy','uz','E','t','w','pdg'): r2[a]=r[a]
    r2['cls']=r['src']; r2['idx']=r['evt']; O.append(pd.DataFrame(dict(rec=list(range(len(r))))).assign(cvol=vol[r['cvol']],fvol=vol[r['fvol']],gen=r['gen'],srcE=r['srcE']).join(pd.DataFrame(r2.byteswap().view(r2.dtype.newbyteorder()) if sys.byteorder=='big' else r2)))
Q=pd.concat(O,ignore_index=True); Q['w']*=nt/n; Q['r']=np.hypot(Q.x,Q.y); Q['inbeam']=(Q.gen==0)&(Q.fvol=='none'); Q['t']=Q.t.astype(float)
if __name__=='__main__':
    o=np.zeros(len(Q),OUT)
    for a in OUT.names: o[a]=Q[a].to_numpy()
    np.save(W+'source/S2.npy',o); Q.drop(columns='rec').to_parquet(W+'source/S2_full.parquet')
    print('events',n,'of',nt,'records',len(Q)); sp=Q.pdg.map({2112:'n',22:'gamma',2212:'p',11:'e-',-11:'e+',211:'pi+',-211:'pi-',13:'mu-',-13:'mu+'}).fillna('ion'); eb=[0,1e-7,1e-6,1e-3,.1,1,10,100,1e5]; rows=[]
    for s in('n','gamma','p','e-','e+','pi+','pi-','mu-','mu+','ion'):
        for lo,hi in zip(eb[:-1],eb[1:]):
            m=(sp==s)&(Q.E>=lo)&(Q.E<hi)
            if not m.any(): continue
            g=lambda q:(Q.w[m&q].sum(),np.sqrt((Q.w[m&q]**2).sum())); a=g(Q.inbeam); b=g(~Q.inbeam&(Q.r<10)); c=g(~Q.inbeam&(Q.r>=10)&(Q.r<50)); d=g(~Q.inbeam&(Q.r>=50)); late=g(~Q.inbeam&(Q.t>1e6)); rows.append(dict(sp=s,Elo=lo,Ehi=hi,beam=a[0],scat_r10=b[0],e1=b[1],r10_50=c[0],e2=c[1],r50_450=d[0],e3=d[1],scat_t_gt_1ms=late[0],e4=late[1]))
    R=pd.DataFrame(rows); R.to_csv(W+'S2_summary.csv',index=False); print(R.map(lambda v:v if isinstance(v,str) else f'{v:.2g}').to_string())
    m=~Q.inbeam; print(Q[m].groupby([sp[m],'cvol']).w.sum().sort_values(ascending=False).head(15)); print(Q[m].groupby([sp[m],'cls']).w.sum())
