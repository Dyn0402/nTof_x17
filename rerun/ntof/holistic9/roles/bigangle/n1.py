import glob,os,sys,numpy as np,pandas as pd
os.chdir('/media/ucla/work/ntof_pass2/holistic4/pairs2'); sys.path.insert(0,'.'); import simlib as S
N6='/media/ucla/work/ntof_pass2/holistic6/neigh/sim/'; X='/media/ucla/work/ntof_pass2/holistic3/xs/nosheet/sim/'
for b in [X+x for x in ('B2_1','pubd_1','meas_1','meas_2','drawn_1','drawn_2','A2_1')]+S.runs('b12_*')+sorted(f[:-6] for f in glob.glob(N6+'n12_*_n.txt'))+sorted(f[:-6] for f in glob.glob(N6+'r2_*_n.txt'))[:2]:
    d,n=S.read([b]); t=d[d.tr&d.trk]; w=d[d.wall]; j=t.merge(w,on='id'); nb=~(j.arm_x+j.arm_y).isin([1,5])&(j.arm_x!=j.arm_y); y=nb&j.trk_y; ne=int(open(b+'_ne.txt').read()) if os.path.exists(b+'_ne.txt') else 0
    print(b.split('/')[-1],'n',n,'ne',ne,'rows max event',d.event.max(),'own trg/decay/arm %.4f'%(len(t)/4/n),'neigh wall/1e6 %.1f'%(nb.sum()/n*1e6),'neigh wall+track/1e6 %.2f +- %.2f'%(y.sum()/n*1e6,y.sum()**.5/n*1e6),'per trigger %.2e'%(y.sum()/max(len(t),1)))
