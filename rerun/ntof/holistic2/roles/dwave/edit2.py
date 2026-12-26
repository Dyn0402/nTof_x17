s=open('live_cm.py').read()
s=s.replace("""        q=c.reshape(-1,nb); q=q[""","""        s.tmpl=[]; s.G=np.flatnonzero((s.noise>GRP*np.median(s.noise[~s.never]))&~s.never&(s.noise<200))   # noisy group
        if len(s.G)>=20:                                      # two templates common to the group, fixed pattern V per file
            Y=R[:,:,s.G].copy()
            for _ in range(NTMPL):
                n=1.4826*np.median(np.abs(Y),(0,1)); _,_,vt=np.linalg.svd((np.clip(Y,-5*n,5*n)/n).reshape(-1,len(s.G))[:40000],full_matrices=False)
                V=(vt[0]*n).astype(np.float32); k=np.abs(vt[0])>.4*np.abs(vt[0]).max(); s.tmpl.append((V,k)); Y-=np.median(Y[:,:,k]/V[k],2)[...,None]*V
            s.noise[s.G]=np.maximum(1.4826*np.median(np.abs(Y),(0,1)),1e-3)
        q=c.reshape(-1,nb); q=q[""")
s=s.replace("""        if blocked.any(): blocked|=~bad&(np""","""        if s.tmpl:
            g=~bad[s.G]; Y=W[:,s.G]
            for V,k in s.tmpl:
                j=k&g
                if j.sum()<NGRP: blocked[s.G]|=g; break        # too few working channels to measure the template: censored
                Y=Y-np.median(Y[:,j]/V[j],1)[:,None]*V
            W[:,s.G]=Y
        if blocked.any(): blocked|=~bad&(np""").replace("LOW = 64, 8, 1500, 0.2, 3.5, 3.0","LOW = 64, 8, 1500, 0.2, 3.5, 3.0\nGRP, NTMPL, NGRP = 1.6, 2, 7")
s=s.replace("""  4. subtract beta x common mode""","""  4. remove two further waveforms shared by the ~50 noisy channels of a view (median over the group of residual / fixed pattern);
     their noise falls from 60-80 to ~15 ADC, that of the other channels;
  3b. subtract beta x common mode""")
open('live_cm.py','w').write(s)
