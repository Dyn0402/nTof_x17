P=' --pub-capsule --wrap-profile /media/ucla/work/ntof_pass2/holistic3/xs/new/profile_B2.txt'
N='--flash-ps-turn 141.84 --flash-ps-axis -6.9 -3.8 '; O='' ; import os
n={k:sum(1 for l in open(k+'.txt'))-1 for k in('B1','B0','F','S')}
C=dict(he_new=N+'--capsule-pose -14.61,-35,-9.63,-0.061,0.148'+P, none_new=N+'--target none', b4c_new=N+'--slab B4C:2.5 --slab-radius 30.25 --slab-pos -28.6,-28,-3.8',
 he_old='--capsule-pose -10,-35,-4.5,-0.082,0.097', b4c_old='--slab B4C:2.5 --slab-radius 30.25 --slab-pos -20.8,-28,2.5', he_newV=N+'--capsule-pose -14.61,-35,-9.63,-0.061,0.148', he_oldP='--capsule-pose -10,-35,-4.5,-0.082,0.097'+P,
 he_noturn='--flash-ps-turn 0 --flash-ps-axis -6.9 -3.8 --capsule-pose -14.61,-35,-9.63,-0.061,0.148'+P,
 he_near=N.replace('-6.9 -3.8','-9.0 -5.3')+'--capsule-pose -14.61,-35,-9.63,-0.061,0.148'+P, he_far=N.replace('-6.9 -3.8','-4.8 -2.3')+'--capsule-pose -14.61,-35,-9.63,-0.061,0.148'+P)
J=[]; s=100
def j(c,f,l,tag=None,extra=''):
    global s; s+=1; J.append(f'PS=$PWD/{f}.txt ./run.sh {tag or c+"_"+f} 0 {n[f]} {l} {s} {C[c]} {extra}')
for c in('he_new','none_new','b4c_new','he_old'): j(c,'B1',60)
j('none_new','F',50)
j('he_new','B0',10); j('none_new','B0',10); j('b4c_new','B0',10); j('he_old','B0',10); j('he_new','S',6)
j('none_new','F',50,'none_fix_F','--flash-ps-mode 1'); j('he_new','F',25)
for c in('he_newV','he_oldP','b4c_old','he_noturn','he_near','he_far'): j(c,'B1',40)
open('jobs.txt','w').write('\n'.join(J)+'\n')
