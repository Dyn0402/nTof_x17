import uproot,numpy as np,glob
for f in ['Final']+sorted(glob.glob('/media/ucla/work/ntof_pass2/holistic2/protons/flux/*.root')):
    if f=='Final': f='/home/dylan/PycharmProjects/nTof_x17/ear2_beam/data/Final_evaluated_flux_Phase4_EAR2.root'
    r=uproot.open(f); print(f.split('/')[-1])
    for k,c in r.classnames().items():
        if not c.startswith('TH1'): print('  ',k,c); continue
        h=r[k]; v,e=h.to_numpy(); s=''
        d=np.log(e[1:]/np.maximum(e[:-1],1e-9)); m=(e[:-1]>=7.79)&(e[1:]<=11.1); m2=(e[:-1]>=.0099)&(e[1:]<=.1005); m3=(e[:-1]>=.99)&(e[1:]<=100.5)
        print('  ',k,c,h.member('fTitle'),len(v),e[0],e[-1],'E dN/dE mean 7.8-11: %.4g, int 10-100meV %.4g, 1-100 eV %.4g'%(v[m].mean() if m.any() else 0,(v*d)[m2].sum(),(v*d)[m3].sum()))
