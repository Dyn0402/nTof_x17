"""height.py -- height of the B4C disc from the 478 keV light at the two ends of each wall bar. Per wall group: ln(gain end1 / gain end2) from the 478 step for each assumed height y, minus the same from reference events whose height on the wall is known.
Reference: wall x plastic pairs of the 3He runs of the same week (4-20 ms, 3He capsule and set-up: mean height ASSUMED as in the simulated capsule electrons). The true y gives difference 0 -> f/height.csv"""
import sys; sys.path.insert(0,'f'); from share2 import *
def ref(rs):
    P=[]
    for r in rs: z=np.load(f'/media/ucla/work/ntof_pass2/holistic/early/d/e_{r}.npz'); p=z['P']; P.append(p[(p['t']>4)&(p['t']<20)&(np.abs(p['dt'])<60)&(p['p']>60)&(p['w1']+p['w2']>45)])
    P=np.concatenate(P); return {(a,g):(np.median(np.log(q['w1']/q['w2'])),1.25*np.std(np.log(q['w1']/q['w2']))/len(q)**.5,len(q)) for a in range(4) for g in range(4) for q in [P[(P['arm']==a)&(P['grp']==g)]]}
R3=ref([224456,224457,224462,224464,224467]); RB=ref([224450,224451,224452,224453,224454])
def capv():   # simulated mean height of wall hits of capsule electrons above the wall cut
    import glob; L='/media/dylan/data/x17/holistic2/yield/sim/c'; x=np.concatenate([np.fromfile(L+f'{k}_light.f32','f4').reshape(-1,29) for k in(1,2)]); o={}
    for a in range(4):
        for g in range(4): q=x[(x[:,1]==G4['ABCD'[a]])&(x[:,17+3*g]>.35)]; o[a,g]=np.median(q[:,19+3*g]/q[:,17+3*g])
    return o
CV=capv(); print('capsule electrons, median height on the wall',round(np.mean(list(CV.values())),1)); rows=[]
import os
for tag,y in(('Gy-260',-260),('Gy-150',-150),('Gy-100',-100),('G21a',-45),('Gy-15',-15),('Gy60',60)):
    if not os.path.exists(f'f/sim/{tag}_n.txt'): continue
    r=fit2(tag,.3,.13,.34); d,_=mc(tag); print(tag,'median share',round(r.share.median(),3),'arms',r.groupby('arm').share.median().round(2).to_dict(),'mean height on wall',round(float(d[:,[19,22,25,28]].sum()/d[:,[17,20,23,26]].sum()),1))
    for ch,q in r.groupby('ch'):
        if len(q)<2 or (q.chi2>15).any(): continue
        a='ABCD'.index(ch[0]); g=int(ch[1])-1; lam=S.W.lam_mm[ch]; k=q.set_index('end').k; G=np.log(k[1]/k[2]); Gr=R3[a,g][0]-2*CV[a,g]/lam; rows.append(dict(y=y,ch=ch,dv=(G-Gr)*lam/2,share=q.share.mean()))
D=pd.DataFrame(rows); D.to_csv('f/height.csv',index=False)
for y,q in D.groupby('y'): print('assumed y',y,'gain-ratio mismatch as height: median %.0f mean %.0f +- %.0f mm (n %d)'%(q.dv.median(),q.dv.mean(),q.dv.std()/len(q)**.5,len(q)),q.groupby(q.ch.str[0]).dv.median().round(0).to_dict())
print('B4C minus 3He pairs, height (mm):',{('ABCD'[a]+str(g+1)):round((RB[a,g][0]-R3[a,g][0])*S.W.lam_mm['ABCD'[a]+str(g+1)]/2) for a in range(4) for g in range(4)})
