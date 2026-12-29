from closure import *
for nm,r in(('no 12B in the scale',New(9,'K')),('K',New(2,'K')),('tracks only',New(0,'K','_nocos'))):
    for t in((40.,74.),(40.,52.),(52.,74.)):
        N,e,Na,bd,o2,fs=run(r,None,t=t); print(nm,t,{c:round(N[c]/(N['hw'] if c!='hw' else 1),3) for c in CUT},'err',{c:round(e[c]/N['hw'],3) for c in CUT}); 
        if t[1]-t[0]==34: print(pd.DataFrame(Na).round(0).to_string())
