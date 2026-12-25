"""far.py -- horizontal pointing.  s = signed horizontal miss distance of the line to the source axis (x -10.9, z -4.5), in the plane through the axis parallel to the chamber.
Beam (time slices) with the beam-off cosmics subtracted (scaled by live time: 25 Hz of triggers), and the digitised 12B electrons.  Prints the share beyond 40/60/100 mm."""
import numpy as np,pandas as pd,simlib as S
G=pd.read_parquet('cache/trg.parquet',columns=['run','tag','ms','bunch','is_flash','matched']); G=G[(G.run>=84)&(G.is_flash!=1)]
import csv
cos=set(r['tag'] for r in csv.DictReader(open('/home/dylan/PycharmProjects/nTof_x17/rerun/ntof/ntof_registry.csv')) if r['rclass']=='cosmic')
B=G[~G.tag.isin(cos)]; bins=[8,12,16,20,25,35,50,74]; nt=np.histogram(B.ms,bins)[0]; nb=B.groupby('tag').bunch.nunique().sum(); print('bunches',nb,'triggers per slice',nt)
RATE=25. # Hz cosmic triggers (trigger team)
rows=[]
for a in 'ACD':
    c=['ev','tag','cosmic','run','ms','p0_x','p0_y','p0_z','d_x','d_y','d_z','x_local','y_local','wall_'+a,'coinc_'+a,'gated','d_hole','q_total','tanx']
    d=pd.read_parquet(f'cache/trk_{a}.parquet',columns=c,filters=[('gated','==',True),('run','>=',80)]); 
    if a=='D': d=d[~d.d_hole]
    ax={'A':('p0_z','d_z','p0_x','d_x',-4.5,-10.9),'C':('p0_z','d_z','p0_x','d_x',-4.5,-10.9),'D':('p0_x','d_x','p0_z','d_z',-10.9,-4.5)}[a]
    t=(ax[4]-d[ax[0]])/d[ax[1]]; d['s']=d[ax[2]]+t*d[ax[3]]-ax[5]; d['yy']=d.p0_y+t*d.d_y
    f=d[d['coinc_'+a]]; C=d[d.cosmic]; 
    # cosmic triggers with scint flags are not available beam-off: use all beam-off triggers
    ncos=G[G.tag.isin(cos)&(G.run!=80)]; Nc=len(ncos)
    hC=[(C.s.abs()>x).sum()/Nc for x in (0,40,60,100)]
    for i in range(len(bins)-1):
        g=d[(~d.cosmic)&(d.ms>=bins[i])&(d.ms<bins[i+1])]; k=[(g.s.abs()>x).sum() for x in (0,40,60,100)]; nc=nb*RATE*(bins[i+1]-bins[i])*1e-3; sub=[k[j]-hC[j]*nc for j in range(4)]
        w=g[g['wall_'+a]]
        rows.append(dict(arm=a,slice=f'{bins[i]}-{bins[i+1]}',n=k[0],cosm=hC[0]*nc/k[0],**{f'f{x}':sub[j]/sub[0] for j,x in enumerate((0,40,60,100)) if j},f60_raw=k[2]/k[0],f60_wall=(w.s.abs()>60).mean(),wall_far=g['wall_'+a][g.s.abs()>60].mean(),wall_near=g['wall_'+a][g.s.abs()<40].mean()))
    d[['cosmic','run','ms','s','yy','x_local','y_local','tanx','wall_'+a,'coinc_'+a,'q_total','p0_x','p0_y','p0_z','d_x','d_y','d_z','ev','tag']].to_parquet(f'cache/far_{a}.parquet')
R=pd.DataFrame(rows); R.to_csv('far_fraction.csv',index=False); print(R.round(4).to_string())
for a in 'AC':
    s=S.b12(a); m=(s.x_local+s.tanx*0); 
    # sim: source at its own drawn position; the horizontal line position at 239.6 mm from the strips; slope sign from the data convention (tan ~ + x/239.6)
    z=s.x_local-s.tanx*239.6; z=z-np.median(z); k=s.ntrk==1; print(a,'digitised 12B lone: n',k.sum(),'beyond 40/60/100 mm',[(z[k].abs()>x).mean().round(4) for x in (40,60,100)],'centre by width',np.quantile(z[k],[.16,.84]).round(1))
