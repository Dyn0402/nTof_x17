import sim,numpy as np,uproot,glob,re; from ntof_calorimetry import scint_cal as sc; r=np.random.default_rng(1)
for m in('one','onen'):
  for f in sorted(glob.glob(sim.B+f'g_{m}_*_clu.root')):
    if 'Run Summary' not in open(f.replace('_clu.root','.log')).read(): continue
    sd=re.search(r'_(\d+)_clu',f)[1]; x=uproot.open(f)['clu'].arrays(library='np'); q=np.load(sim.B+f's_{m}_{sd}.npz'); e=x['ev']; a=x['arm'].astype(int); px=x['u']+x['tu']*sim.GAP[a]-239.6*x['tu']; tr=(x['ntr']>0)&(abs(x['tu'])<.5)&(abs(x['tv'])<.5)&(abs(px)>40); k=0
    for i in np.flatnonzero(tr):
        if x['p'][i].max()<.8 and x['g'][i].max()<.3: continue
        pr=np.mean(sc.triggers(np.repeat(x['p'][i:i+1].astype(float),20,0),np.repeat(x['g'][i:i+1].astype(float),20,0),sim.ARM[a[i]],r,period='prod')[0])
        if pr<.05: continue
        for j in np.flatnonzero((e==e[i])&(a!=a[i])&(sim.OP[a[i]]!=a)&(x['p'].max(1)>.5)):
            k+=1; print(f"E {q['E'][e[i]]:.1f} D {q['D'][e[i]]:.0f} w {q['w'][e[i]]/np.median(q['w']):.1f} pr {pr:.1f} px {px[i]:.0f} tag arm p {x['p'][i].round(1)} g {x['g'][i].max():.1f} ke {x['ke'][i]:.1f} | partner p {x['p'][j].round(1)} g {x['g'][j].max():.2f} ntr {x['ntr'][j]} dt {x['t'][j]-x['t'][i]:.1f}")
    print(f[-20:],k)
