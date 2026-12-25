from lib import *
O=pd.read_parquet('q6_pairs.parquet'); e=np.array([4,5,6,7,8,9,10,11.5,13.4,16,20,30]); O['pr']=[''.join(sorted(ARM[i]+ARM[j])) for i,j in zip(O.arm,O.arm2)]
for t0,t1 in((3,5),(5,8),(8,12),(12,20),(25,76)):
    print(t0,t1)
    for p in('AB','AD','BC','CD','AC','BD'):
        z=O[(O.pr==p)&(O.t>=t0)&(O.t<t1)]; on=z[z.k=='on']; of=z[z.k=='off']; print('  ',p,len(on),len(of),np.histogram(on.S,e)[0],'median own P %.1f other P %.1f, W %.2f %.2f'%(on.p.median(),on.p2.median(),on.w.median(),on.w2.median()))
