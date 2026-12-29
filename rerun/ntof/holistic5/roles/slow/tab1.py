import numpy as np; Z=np.load('/media/ucla/work/ntof_pass2/holistic4/moder/cube.npz'); T=Z['T']; 
for p in('none','B4C','3He'):
    E='E_3He' if p=='3He' else 'E_none'
    for n,(u,v) in dict(soft=(0,3),step=(3,6),e25_3=(6,8),hard=(8,24)).items():
        s=lambda k,i=0:Z[k][i][:,:,u:v].sum((0,2)); d=Z[f'D_{p}_0'][:,:,u:v].sum((0,2)); H,N,e=s(f'H_{p}'),s(f'N_{p}'),s(E); g=H+N+e; eg=np.sqrt(s(f'H_{p}',1)+s(f'N_{p}',1)+s(E,1))
        print(p,n,'data',d.round(0),'H',H.round(0),'N',N.round(0),'E',e.round(0)); print('      ratio',(d/g).round(2),'+-',(d/g*np.sqrt(Z[f'V_{p}_0'][:,:,u:v].sum((0,2))/d**2+(eg/g)**2)).round(2))
print(T)
