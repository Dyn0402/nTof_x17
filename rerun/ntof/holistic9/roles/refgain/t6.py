from fit import *
S=S[S.u<1786.35e6].copy(); S['e0']=S.e; ENVC=['P','Tm2','To','He']; best={'A':(.5,10),'C':(.4,6),'D':(.7,5)}
def amp(q,col,e=None,nboot=100,cols=ENVC):
    q=q[np.isfinite(q[col])]; k,t=best[q.arm.iloc[0]]; z=np.interp(q.u,gI,Q[KS.index(k),TS.index(t)]); w=1/np.asarray(q.e if e is None else e(q),float); M=np.c_[design(q,cols),z]; y=q[col].values.astype(float); c=lsq(M,y,w)[0][-1]
    bl=(q.u//21600).astype(int).values; ub=np.unique(bl); rng=np.random.default_rng(3); b=[lsq(M,y,w*np.sqrt(np.bincount(rng.choice(len(ub),len(ub)),minlength=len(ub))[np.searchsorted(ub,bl)]))[0][-1] for _ in range(nboot)]
    return c,np.std(b)
print('amplitude of q for each observable (ln units unless marked); - = falls with dose')
for a in 'ACD':
    for smp in (True,False):
        q=S[(S.arm==a)&(S.cos==smp)].copy(); 
        for v in 'xy': q['ln'+v]=np.log(q['ne'+v]); q['lf'+v]=np.log(q['f'+v]); q['ls'+v]=np.log(q['n'+v]); q['lu'+v]=np.log(q['u50'+v]); q['le'+v]=np.log(q['ue'+v])
        o=[f'{n} {amp(q,c)[0]:+.3f}({amp(q,c)[1]:.3f})' for n,c in (('r','r'),('x','rx'),('y','ry'),('q10','q10'),('q90','q90'),('near share x','lnx'),('y','lny'),('far share x','lfx'),('y','lfy'),('strips x','lsx'),('y','lsy'),('median drift time x','lux'),('y','luy'),('column length x','lex'),('y','ley'))]
        if smp and a!='D': o+=[f"A-C crossing {'%+.3f(%.3f)'%amp(q,'r_ac',lambda z:np.hypot(1.25*z.s/np.sqrt(z.n_ac),.01))} others {'%+.3f(%.3f)'%amp(q,'r_nac')}"]
        if not smp: o+=['corrected q_rel %+.3f(%.3f)'%amp(q,'qr')]
        print(a,'muons' if smp else 'electrons',' '.join(o))
