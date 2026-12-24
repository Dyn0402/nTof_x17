import xio,uproot,numpy as np
t=uproot.open(xio.XF(xio.LIB+'neutron_bg_job000_t0.root')); h=t['HitTree'].arrays(['eventID','trackID','parentID','detType','particle','ke','origin_ke','origin_proc','origin_vol'],library='np',entry_stop=1500000)
pt=h['particle'].astype(str);dt=h['detType'].astype(str)
print(np.unique(pt,return_counts=True));g=pt=='gamma';print(np.unique(dt[g],return_counts=True)); print(np.unique(h['origin_proc'][g].astype(str),return_counts=True))
print(h['origin_ke'][g][:20],h['ke'][g][:20])
e=t['EventTree'].arrays(['eventID','capture_vol','capture_proc','cap_x','cap_y','cap_z'],library='np',entry_stop=5);print(e)
c=t['ConvPairTree'];print(c.keys(),c.num_entries)
