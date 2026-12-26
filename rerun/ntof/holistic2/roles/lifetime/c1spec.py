"""c1spec.py -- C1 and all bars: trigger spectrum in E at 45-79 ms in beam windows minus nothing, against beam-off (Hz per bin)"""
import numpy as np,glob
E=np.r_[np.arange(3,13,1),13,15,17,20,25,30,40,60,100,1e3]; S=np.zeros((8,len(E)-1));N=0;Ob=np.zeros((8,len(E)-1));No=0
W=[[],[]]
for f in sorted(glob.glob('ev/2*.npz')):
    r=int(f[3:9]); z=np.load(f)
    if 'T' in z.files:
        T=z['T']; T=T[(T['ctl']==0)&(T['t']>45)&(T['t']<79)]; N+=len(z['bn'])*.034; S+=np.histogram2d(T['a']*2+T['bar'],T['E'],[np.arange(9)-.5,E])[0]; k=T['E']>13; W[0].append(T['W'][k&(T['a']==2)&(T['bar']==0)])
    elif r>=224608 and r not in(224622,224627,224651,224658,224706) and 'Z' in z.files:
        Z=z['Z']; No+=len(z['bn'])*.08; Ob+=np.histogram2d(Z['a']*2+Z['bar'],Z['E'],[np.arange(9)-.5,E])[0]
        if 'W' in Z.dtype.names: W[1].append(Z['W'][(Z['E']>13)&(Z['a']==2)&(Z['bar']==0)])
print('E lo',E[:-1])
for i in range(8): print('ABCD'[i//2]+str(i%2+1),'beam mHz',(S[i]/N*1e3).round(0).astype(int),'\n   off mHz',(Ob[i]/No*1e3).round(0).astype(int),' counts off',Ob[i][10:].astype(int))
for w in W:
    if w: w=np.concatenate(w); print('C1 wall E >13',len(w),np.percentile(w,[5,25,50,75,95]).round(2))
