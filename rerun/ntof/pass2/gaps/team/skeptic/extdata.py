import sys,glob,re,numpy as np,pandas as pd,extent as X,os
L0='/media/ucla/work/ntof_pass2/d239/lines/'
def ntof(arm):
    L=pd.read_parquet(L0+('bd_lines' if arm=='D' else 'lines')+'.parquet');L['run']=L.run.astype(str).str.replace('run_','').astype(int);a=arm.lower()
    L['j_x'],L['j_y']=(L.jz,L.jy) if arm=='D' else (L.jx,L.jy)
    L=L.drop_duplicates(['run','subrun','tag','event_id']).set_index(['run','subrun','tag','event_id'])
    import json
    out={}
    for p in 'xy':
        o=[[],[],[],[],[]]
        for f in glob.glob(f'wf/{arm}{p}_*.npz'):
            m=re.match(rf'{arm}{p}_(\d+)_(cosbounce_cos_\d+)_(.*)\.npz',os.path.basename(f));z=np.load(f)
            if not len(z['eid']):continue
            pos=POS[arm][p];k=L.loc[[(int(m[1]),m[2],m[3],int(e)) for e in z['eid']]]
            i,C,S,cen=X.prep(z['W'],z['noise'],pos,k['j_'+p].to_numpy())
            if not len(i):continue
            for a_,b in zip(o,(k['j_'+p].to_numpy()[i],C,S,k['x_local_'+a].to_numpy()[i],k['y_local_'+a].to_numpy()[i])):a_.append(b)
        out[p]=[np.concatenate(a_) for a_ in o]
    return out
POS={a:{p:np.load(f'wf/simW_{a}_{g}.npz')['pos'+p] for p in 'xy'} for a,g in(('D','26'),('A','28'),('C','28.6'))}
if __name__=='__main__':
    for arm in 'DAC':
        O=ntof(arm);np.savez(f'ext_{arm}.npz',**{f'{p}_{i}':v for p in 'xy' for i,v in enumerate(O[p])})
        for p in 'xy':
            j,C,S,u,v=O[p];X.show(f'nTOF {arm}{p}',j,C,S,True)
            for lab,m in(('x<0',u<0),('x>0',u>=0)):X.show(f'   {lab}',j[m],C[m],S[m])
    for arm in 'DC':
        for p in 'xy':
            z=np.load(f'wf/bench_{arm}{p}.npz');j=z['j'+p];i,C,S,cen=X.prep(z['W'],z['noise'],z['pos'],j);u=199.29-z['rx'][i]
            np.savez(f'ext_bench_{arm}{p}.npz',j=j[i],C=C,S=S,cen=cen,rx=z['rx'][i],ry=z['ry'][i])
            X.show(f'bench {arm}{p}',j[i],C,S,True)
            for lab,m in(('x_ref lo',z['rx'][i]<200),('x_ref hi',z['rx'][i]>=200)):X.show(f'   {lab}',j[i][m],C[m],S[m])
