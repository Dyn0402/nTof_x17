"""clo.py -- closure of the three-part sampling: one plain isotropic run against inner box + ring box + rest. Ordered A-C pairs per birth, 20-200 mm, and the widths. -> clo.csv"""
import simobs as M, sys; from xs import *; import xs,glob; from okw import mc,sel,st
O=[]; C=HERE+'/sim_closure/'; o=M.files
for c,n in (('pl','plastic'),('wa','wall')):
    M.files=lambda k,p,n=n: sorted(f[:-6] for f in glob.glob(C+f'clo_{n}_*_n.txt')) if p=='iso' else []
    a=M.build(classes=(c,)); M.files=o; b=M.build(classes=(c,))
    for nm,j in (('plain isotropic',a),('three parts',b)):
        j=j.reset_index(drop=True); j['h']=1.; m=mc(j); g=((j.vax>=20)&(j.vax<200)&(j.open>129.1)&(j.doca<20)&(j.vy.abs()<45)).to_numpy(); w=j.w0.to_numpy(); z=m[sel(m,20,200)]; O.append(dict(cls=c,sample=nm,pairs=int(g.sum()),weight=w[g].sum(),err=np.sqrt((w[g]**2).sum()),trig_in=np.average(j.trig_in[g],weights=w[g]),silent_out=np.average(j.pE_out[g]<.65,weights=w[g]),**st(z,w[z.k])))
O=pd.DataFrame(O); O.to_csv('clo.csv',index=False); print(O.round(3).to_string())
