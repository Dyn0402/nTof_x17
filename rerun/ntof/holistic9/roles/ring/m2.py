"""unskimmed samples (complete decays): origin of the second track by ring, weights = pairs expected in the data"""
import re; s=open('m1.py').read(); s=s.replace("sys.argv=['x','spec']","sys.argv=['x','spec','full12']").replace("new=sorted(f[:-6] for f in glob.glob(N6+'/sim/r2_*_n.txt'))","new=[X3+x for x in ('B2_1','pubd_1','meas_1','meas_2','drawn_1','drawn_2','A2_1')]+S.runs('b12_*')+sorted(f[:-6] for f in glob.glob(N6+'/sim/n12_*_n.txt')); print([(os.path.basename(b),open(b+'_n.txt').read().strip()) for b in new])").replace("; O=[]","; O=[]\n",1).replace("mod.parquet","mod_full.parquet"); a="[X3+'B2_1']+S.runs('b12_*')+full"; q="q=inspect.getsource(M.model)"
s=s.replace(q,q+".replace(\"[X3+'B2_1']+S.runs('b12_*')+full\",\"old+full\")"); exec(s)
q=R[R.kind=='b12'].copy(); q['born']=np.where(~np.isfinite(q.ox),'?',np.where(np.hypot(q.ox+12.2,q.oz+5.7)<60,'cap','else')); z=(q.doca<20)&(q.vy.abs()<45)
def tab(q,z): 
    for a,b in ((0,20),(20,60),(60,150),(150,350),(0,1e9)):
        k=z&q.vax.between(a,b) if b<1e9 else q.w>0
        for o in ('cap','else','?'): y=q[k&(q.born==o)]; print(a,b,o,'%.2f +- %.2f'%(y.w.sum(),(y.groupby('id').w.sum()**2).sum()**.5),'events',y.id.nunique())
tab(q,z); print(q[q.born=='else'].drop_duplicates('id').groupby(['ov','op2']).size().sort_values(ascending=False).head(15)); print(q[q.born=='else'].drop_duplicates('id')[['ox','oy','oz','ov','op2','ke2','t','pair','c1','c2','w']].to_string())
