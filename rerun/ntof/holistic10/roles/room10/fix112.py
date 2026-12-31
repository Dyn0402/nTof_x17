"""fix112.py -- the old clusters (ROOM1227, Geant4 11.2.1) with the element fractions of thermal captures in the hall corrected per material family: weight (new/old fraction) from the local 11.4.3 runs with the OLD inputs. Set-up materials untouched. Decays (28Al) are scaled as their Al. -> fix112.csv"""
import re,glob,numpy as np,pandas as pd,ana10 as A
fam=lambda m:re.sub(r'_[\d.e-]+$','',m)
def fr(fs): d=pd.concat([pd.read_csv(f) for f in fs]); d=d[(d.kind==1)&d.mat.str.startswith('R_')]; d['f']=d.mat.map(fam); g=d.groupby(['f','Z']).n.sum(); return g,g/g.groupby('f').transform('sum')
n,fn=fr([f'out/{t}_tally.csv.gz' for t in('ohe_th','ohe_e5','ono_th','ob4_th')]); o,fo=fr(glob.glob(A.O3+'eos/n*/n*_th_*_tally.csv.gz')+glob.glob(A.O3+'eos/b4n/*_th_*_tally.csv.gz')+glob.glob(A.O3+'eos/nplate/*_e5_*_tally.csv.gz'))
q=pd.DataFrame(dict(n=n,fn=fn,fo=fo)).fillna(0); q['r']=np.where((q.n>=20)&(q.fo>0),q.fn/q.fo,1.); print(q[(q.n>300)].round(3).to_string())
R=[]
for s in('none','B4C','3He','E_none','E_3He'):
    x=A.load('old',s); d,sub,pre=A.SETS['old',s]; f=sorted(glob.glob(d+pre+'*_tally.csv.gz')); vm=pd.concat([pd.read_csv(g)[['vol','mat']] for g in f[:40]]).drop_duplicates('vol').set_index('vol').mat; per={'E_none':'none','E_3He':'3He'}.get(s,s)
    F=np.ones(len(x['w'])); u,i=np.unique(np.c_[x['vol'],x['Z'],x['kind'],x['A']],axis=0,return_inverse=True); i=i.ravel(); L=np.ones(len(u))
    for k,(v,Z,kd,a) in enumerate(u):
        m=vm.get(v,'')
        if str(m).startswith('R_'):
            if kd==1: L[k]=q.r.get((fam(m),Z),1.)
            elif kd==3 and a==28: L[k]=q.r.get((fam(m),13),1.)
    a=A.obs(x,per); x['w']=x['w']*L[i]; b=A.obs(x,per)
    for k in a:
        if k[0]!='_': R.append(dict(set=s,q=k,old=a[k][0],fixed=b[k][0],ratio=b[k][0]/max(a[k][0],1e-9)))
R=pd.DataFrame(R); R.to_csv('fix112.csv',index=False); print(R.pivot_table(index='q',columns='set',values='ratio',sort=False).round(3).to_string())
