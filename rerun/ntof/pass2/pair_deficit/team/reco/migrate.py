"""migrate.py -- triggered events with >=2 long leptons of which <2 enter inside |tan|<0.5, that still give >=2 tracks: real pairs added to the
prediction (missed by r2*eps2).  30k digi samples; one-to-one truth matching with the step lines; weight = 1/selection."""
import re,sys; sys.argv=['x']; src=open('/media/ucla/work/ntof_pass2/pair5/team/reco/direct.py').read()
i=src.index('    print(\'   digitised & triggered\''); src=src[:i]
src+='''
    from ntof_cosmics.g4_digi.run_digi import _read_steps
    from ntof_cosmics.g4_digi.pair_response import lepton_lines
    z=Q[(Q.nlong>=2)&(Q.nacc<2)&(Q.n>=2)]; m=[]
    for q in z.itertuples():
        L=lepton_lines(_read_steps(f'/media/dylan/data/x17/ntof_cosmics/g4_digi/steps_ear2_he055e49/s{q.file[-3:]}.parquet',ga,{(q.file,q.eventID)})); free=list(range(len(q.tr))); k=0
        for l in L.itertuples():
            c=sorted((max(abs(q.tr[i][0]-(199.29-l.u_mesh)),abs(q.tr[i][2]-(199.29+l.v_mesh))),i) for i in free)
            if c and c[0][0]<10: k+=1; free.remove(c[0][1])
        m.append(k)
    m=np.array(m); T1=(Q.n>=1).sum(); sel=ev[(ev.nlong>=2)&(ev.nacc<2)].wall.mean(); k2=(m>=2).sum(); tot=(Q.w*(Q.n>=1)).sum()
    print(f'   {a}: events >=2 reco from outside entry acceptance {len(z)}, both matched {k2}; selection of this class {sel:.3f}; adds {100*k2/sel/tot:.3f} +- {100*np.sqrt(max(k2,1))/sel/tot:.3f} %')
'''
src=src.replace("print('   share kept","w=None;print('   share kept")
src=src[:src.index("    n1=Q.n>=1") if "    n1=Q.n>=1" in src else len(src)] if False else src
exec(src)
