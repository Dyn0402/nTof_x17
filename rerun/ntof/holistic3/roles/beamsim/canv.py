import uproot,numpy as np,pickle
W='/media/ucla/work/ntof_pass2/holistic3/beamsim/in/flux/'
def walk(o,p,out):
    n=type(o).__name__
    cn=getattr(o,'classname',n)
    nm=''
    try: nm=o.member('fName')
    except Exception: pass
    if cn.startswith('TH1'):
        v,e=o.to_numpy(); ti=o.member('fTitle'); print('  '*len(p),cn,nm,'|',ti,len(v),e[0],e[-1]); out['/'.join(p)+'/'+nm+'|'+ti+'|%d'%len(out)]=(v,e,np.sqrt(np.asarray(o.member('fSumw2'))[1:-1]) if len(o.member('fSumw2')) else None)
    elif cn.startswith('TGraph'):
        print('  '*len(p),cn,nm,'|',o.member('fTitle'),len(o.member('fX'))); out['/'.join(p)+'/'+nm+'|%d'%len(out)]=(np.array(o.member('fX')),np.array(o.member('fY')),None)
    elif cn=='TLegendEntry': print('  '*len(p),'LEG',o.member('fLabel'))
    try: L=o.member('fPrimitives')
    except Exception: return
    for x in L: walk(x,p+[nm],out)
out={}
for f in('28APR23_ratios_flux_EAR2.root','SiMon2_flux.root'):
    F=uproot.open(W+f)
    for k in F.keys():
        try:
            if F[k].classname=='TCanvas': print('##',f,k); walk(F[k],[k],out)
        except Exception as ex: print(k,'ERR',repr(ex)[:300])
pickle.dump(out,open('/media/ucla/work/ntof_pass2/holistic3/beamsim/canv.pkl','wb'))
