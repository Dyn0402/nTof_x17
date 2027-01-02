"""morestat.py -- the field outside the beam with ~20-60 times the events of beamsim: same geometry and code (hall_s2.cc, desktop Geant4 11.4.3), only source neutrons above 13.6 MeV, tracks below 13 MeV killed. Folded with fold.run. -> fold_more.csv"""
import glob,json,sys,numpy as np,pandas as pd; sys.path[:0]=['/home/dylan/PycharmProjects/nTof_x17/ntof_gamma_flash/hall_g4','.']
from records import REC; import fold; W='/media/ucla/work/ntof_pass2/holistic3/beamsim/source/'; OUT=np.load(W+'S2_outside.npy')[:0].dtype; N0=len(np.load('/tmp/refb12/S1_fast.npy',mmap_mode='r')); A=[]
def load(tag):
    L=[];n=0
    for f in sorted(glob.glob(f'/tmp/refb12/runs/{tag}_*.json')):
        j=json.load(open(f)); n+=j['events']; r=np.fromfile(f[:-5]+'.rec',REC); vol=np.array(j['volumes']+['none']); o=np.zeros(len(r),OUT); o['h']=1847
        for a in('x','y','ux','uy','uz','E','t','w','pdg'): o[a]=r[a]
        o['idx']=r['evt']+j['first']; L.append((o,~((r['gen']==0)&(vol[r['fvol']]=='none'))))
    o=np.concatenate([x[0] for x in L]); k=np.concatenate([x[1] for x in L]); o['w']*=N0/n; print(tag,'events',n,'of',N0,'records outside',k.sum(),'n>13.6 weight',o['w'][k&(o['pdg']==2112)&(o['E']>13.6)].sum()); return o[k]
if __name__=='__main__':
    a=np.load(W+'S2_outside.npy'); print('beamsim n>13.6 weight',a['w'][(a['pdg']==2112)&(a['E']>13.6)].sum()); R=[fold.run(a,'beamsim')]
    for t in sys.argv[1:]: R.append(fold.run(load(t),t,200))
    o=pd.concat(R); o.to_csv('fold_more.csv',index=False); print(o[['src','cls','xs','atoms','boot','neff','maxshare','nsrc','flu','peak_share']].round(3).to_string())
