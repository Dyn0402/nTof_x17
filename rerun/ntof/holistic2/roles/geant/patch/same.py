"""same.py <a.root> <b.root> -- are HitTree and EventTree equal, entry by entry?  Branches uproot cannot read (baskets of empty strings only) are listed; compare them with same_str.C"""
import sys,uproot,numpy as np
for t in('HitTree','EventTree'):
    a,b=[uproot.open(f)[t] for f in sys.argv[1:3]]; bad=[];skip=[]; assert a.keys()==b.keys() and a.num_entries==b.num_entries
    for k in a.keys():
        try: x,y=a[k].array(library='np'),b[k].array(library='np')
        except IndexError: skip.append(k); continue
        if not (np.array_equal(x,y,equal_nan=True) if x.dtype!=object else (x==y).all()): bad.append(k)
    print(t,'entries',a.num_entries,'branches',len(a.keys()),'different:',bad or 'none','not read:',skip or 'none')
