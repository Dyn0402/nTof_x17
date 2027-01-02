"""rered.py RUN NBUNCH -- own reduction of a few bunches straight from EOS (uproot, root://), compared with b12ctr11's list: trees in the file, number of plastic pulses by band, own-wall share, protons."""
import sys,io,numpy as np,pandas as pd,uproot; exec(open('/media/ucla/work/ntof_pass2/holistic3/flight/xio.py').read().split('"""',2)[2])
from ntof_calorimetry import scint_cal as sc
r,NB=int(sys.argv[1]),int(sys.argv[2]); u=url(r)[0]; f=uproot.open(XF('root://eospublic.cern.ch/'+u)); ks=sorted({k.split(';')[0] for k in f.keys()}); print(r,u.split('/')[-1],'LIQ trees:',[ (k,f[k].num_entries) for k in ks if 'LIQ' in k or 'SILI' in k])
ix=f['index'].arrays(library='np'); print({k:ix[k][:2] for k in ix if 'ate' in k or 'ime' in k}); b,p=ix['BunchNumber'],ix['PulseIntensity']
if NB:
    d=pd.read_parquet(f'../b12ctr11/run/q_{r}.parquet'); first=np.sort(b[p>1e11])[:NB+1]; lim=first[NB]; per=sc.period_of(r); tot={}
    for ia,a in enumerate('ABCD'):
        q={}
        for fam in('PSS','WAL'):
            t=f[fam+a]; n=0; L=[]
            for st in range(0,t.num_entries,1000000):
                z=t.arrays(['BunchNumber','detn','tof','tflash','amp'],library='np',entry_start=st,entry_stop=min(st+1000000,t.num_entries)); L.append(pd.DataFrame(z))
                if z['BunchNumber'].min()>=lim: break
            z=pd.concat(L); z=z[np.isin(z.BunchNumber,first[:NB])]; tf=z.tflash[z.tflash>0].median(); z['t']=(z.tof-tf)/1e6; z['mv']=z.amp*.0306; q[fam]=z[(z.t>1.9)&(z.mv>3)]
        P=q['PSS']; W=q['WAL']
        for bb in(1,2):
            x=P[P.detn==bb]; E=sc.plastic_MeV(x.mv.to_numpy(),f'{a}{bb}',period=per)[0]; k=(E>3)&(E<9)&(x.t>4); mine=x[k]; w=0
            for bn,g in mine.groupby('BunchNumber'):
                ww=W[W.BunchNumber==bn]; has=np.zeros(len(g),bool)
                for s in range(4):
                    A=np.sort(ww.tof[ww.detn==2*s+1].to_numpy()); up=ww[ww.detn==2*s+1].sort_values('tof'); dn=ww[ww.detn==2*s+2].sort_values('tof')
                    if not len(up) or not len(dn): continue
                    i=np.clip(np.searchsorted(dn.tof.to_numpy(),A),1,len(dn)-1); T=dn.tof.to_numpy(); i=np.where(abs(T[i]-A)<abs(T[i-1]-A),i,i-1); ok=abs(T[i]-A)<30; e=sc.wall_MeV((up.mv.to_numpy()+dn.mv.to_numpy()[i])[ok],f'{a}{s+1}')[0]; c=.5*(A+T[i])[ok][e>.15]
                    if len(c): c=np.sort(c); j=np.searchsorted(c,g.tof.to_numpy()-40); has|=(j<len(c))&(c[np.minimum(j,len(c)-1)]<=g.tof.to_numpy()+40)
                w+=has.sum()
            y=d[(d.bar==2*ia+bb-1)&(d.E>3)&(d.E<9)&(d.t>4)&(d.b.isin(first[:NB]))]; print(a+str(bb),'mine',len(mine),'with wall',w,'| b12ctr11',len(y),(y.gE>.15).sum())
