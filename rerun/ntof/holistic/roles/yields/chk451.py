from lib import *
for r in (224451,224456,224457,224700):
    P,dt,bl,q=prep(r); T=trig(P,dt=dt); z=load(r); nb=len(z['bunches']); print(r,len(bl),q.mean(),'per grp',[np.bincount(T['g'][T['a']==a],minlength=4) for a in range(4)],'bar',[np.bincount(T['bar'][T['a']==a],minlength=3)[1:] for a in range(4)])
    n=np.histogram(T['b'],np.r_[bl,bl[-1]+1])[0]; print(' per 40 bunches rate/Q',np.round([n[i:i+40].sum()/q[i:i+40].sum() for i in range(0,len(bl),40)],0)); m=(z['TB'][:-1]>=5e6)&(z['TB'][1:]<=8e6); print(' singles/bunch wall,plast',(z['HW'][:,m].sum(1)/nb).round(1),(z['HP'][:,:,m].sum(2)/nb).round(1).tolist())
    print(' bunch range',bl[0],bl[-1],z['ix_Time'][0],z['ix_Time'][min(len(z['ix_Time'])-1,bl[-1])])
