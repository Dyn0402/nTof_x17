import uproot,glob
for f in sorted(glob.glob('/media/ucla/work/ntof_pass2/holistic3/beamsim/in/flux/*.root')):
    print('##',f.split('/')[-1])
    F=uproot.open(f)
    for k,c in F.classnames(recursive=True).items():
        try:
            o=F[k]; t=getattr(o,'title','')
            if c.startswith('TH'): v,e=o.to_numpy()[:2]; print('  ',k,c,t,o.axis(0).member('fTitle'),len(v),e[0],e[-1],'sum',v.sum())
            else: print('  ',k,c,t)
        except Exception as ex: print('  ',k,c,type(ex).__name__)
