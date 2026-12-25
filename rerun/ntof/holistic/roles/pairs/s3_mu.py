"""s3_mu.py -- Geant4 muons crossing A and C (g4/run.sh mu): expected fraction with a second reconstructed track, for the chamber entered first and last, against the beam-off data (a9_cosmic.py).
The truth pairs are folded with the two-track efficiency against separation of the digitised 12B sample (sim_ghost.py)."""
from lib import *; import glob
from sept26_prelim_analysis import same_chamber_g4 as G
E=np.array([0,12,24,40,80,160,420]); 
def effs():
    Z=pd.read_parquet('cache/sim_ghost.parquet'); D=pd.read_parquet('cache/sim_pairs_truth.parquet'); o={}
    for a in 'AC':
        z=Z[(Z.arm==a)&(Z.file=='pair')].set_index('eventID').join(D.sep); o[a]=z.groupby(pd.cut(z.sep,E),observed=True).nonoise.agg(lambda x:(x>=2).mean()).to_numpy(); 
    return o,{'A':.907,'C':.858},{'A':(47+0)/1500,'C':42/1500}
if __name__=='__main__':
    L=pd.concat([pd.read_parquet(f).assign(file=os.path.basename(f)) for f in glob.glob('g4/mu[0-9]*.parquet')]); print('files',L.file.nunique()); eff,p1,pn=effs(); print({a:eff[a].round(2) for a in eff})
    M=L[L.particle.str.startswith('mu')&L.arm.isin([2,3])]; m=M.pivot_table(index=['file','event'],columns='arm',values='gy0'); L['ext']=L.w_max-L.w_min; Q=[]
    for arm in (2,3):
        Ro,t,_=G.frame(L,arm); q=L[(L.arm==arm)&(L.ext>=20)].copy(); d=np.c_[q.px0,q.py0,q.pz0]@Ro.T; q['tu'],q['tv']=d[:,0]/d[:,2],d[:,1]/d[:,2]; q['um'],q['vm']=q.u0+q.tu*(35.1-q.w0),q.v0+q.tv*(35.1-q.w0); q['ins']=(q.tu.abs()<.5)&(q.tv.abs()<.5); Q.append(q)
    Q=pd.concat(Q); tr=Q.assign(f=(Q.wall_bar_eV>=.285e6)&(Q.plas_bar_eV>=3.2e6)).groupby(['file','event']).f.any(); ismu=Q.particle.str.startswith('mu'); g=Q.groupby(['file','event','arm']); e=g.agg(n=('ins','size'),k=('ins','sum')); mu=Q[ismu&Q.ins].set_index(['file','event','arm'])[['um','vm','tv']]; e=e.join(mu[~mu.index.duplicated()],how='inner'); e['trig']=tr.reindex(e.index.droplevel(2)).to_numpy()
    s=Q[~ismu&Q.ins].merge(e[['um','vm']].add_suffix('_m'),left_on=['file','event','arm'],right_index=True); s['sep']=np.maximum(abs(s.um-s.um_m),abs(s.vm-s.vm_m)); sp=s.groupby(['file','event','arm']).sep.max(); e['sep']=sp; e=e[e.trig].reset_index(); dy=e.event.map; mm=m.reset_index(); mm['d']=mm[2]-mm[3]; e=e.merge(mm[['file','event','d']],on=['file','event'])
    for arm,a in ((2,'A'),(3,'C')):
        for lab,w in (('entered first',(e.d>50) if a=='A' else (e.d<-50)),('entered last',(e.d<-50) if a=='A' else (e.d>50)),('all',e.d.abs()>-1)):
            q=e[(e.arm==arm)&w]; N=len(q); z=q.sep.dropna(); h=np.histogram(z,E)[0]; near=((q.n>=2)&(q.k<2)).mean(); f=((h*eff[a]).sum()/N+near*pn[a])/p1[a]; print(a,lab,'muons',N,'true second %.2f +- %.2f %%'%(100*len(z)/N,100*len(z)**.5/N),'near %.2f %%'%(100*near),'expected reconstructed %.2f %%'%(100*f),h)
    print((Q[~ismu&Q.ins].groupby(['arm','op','ov']).size().sort_values(ascending=False).head(14)))
